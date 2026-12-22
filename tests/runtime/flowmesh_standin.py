"""A local FlowMesh stand-in HTTP service for the row live-wiring gate.

It answers the FlowMesh v1 API that Lumilake's real ``AsyncFlowMesh`` client
calls (workers, workflows, tasks, results and the serve proxy) and executes
submitted work for real: python tasks run their generated source over
upstream results, a serve task answers chats from a test-only model behind
the proxy, and a row Python child runs its generated source over the host's
staged Unix socket.
"""

import hashlib
import json
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import parse_qs, unquote, urlsplit

import yaml
from flowmesh.models.common import TaskType
from flowmesh.models.workers import (
    CPUInfo,
    GpuInfo,
    GpuPlatformInfo,
    MemoryInfo,
    SSHLimits,
    WorkerCapabilities,
    WorkerHardware,
    WorkerInfo,
)

GPU_WORKER = "wkr-gpu-1"
CPU_WORKER = "wkr-cpu-1"
SERVE_MODEL = "Qwen/Qwen3.8-27B-FP8"
SERVE_KEY = "worker-generated-key"
ChatReply = Callable[[int, dict[str, Any]], tuple[int, dict[str, Any]]]
PythonHook = Callable[[str, dict[str, Any], "FlowMeshStandIn"], tuple[int, Any] | None]


class _Server(ThreadingHTTPServer):
    """A threaded stand-in server with room for the 128-call cap burst."""

    daemon_threads = True
    request_queue_size = 128


class _Task:
    def __init__(
        self,
        *,
        task_id: str,
        workflow_id: str,
        node_name: str,
        spec: dict[str, Any],
        raw: dict[str, Any],
        deps: list[str],
    ) -> None:
        self.task_id = task_id
        self.workflow_id = workflow_id
        self.node_name = node_name
        self.spec = spec
        self.raw = raw
        self.deps = deps
        self.status = "PENDING"
        self.error: str | None = None
        self.result: dict[str, Any] | None = None
        self.serve_ready = False
        self.serve_key = SERVE_KEY
        self.serve_model = SERVE_MODEL
        self.stopped = False
        self.dispatched = False
        self.thread: threading.Thread | None = None
        self.chat_calls = 0


def _python_result(items: list[Any]) -> dict[str, Any]:
    return {
        "task_type": "python",
        "exit_code": 0,
        "value": {"items": items},
        "metrics": {},
    }


class FlowMeshStandIn:
    """One local FlowMesh HTTP service with real task execution."""

    def __init__(
        self,
        blob_root: Path,
        *,
        container_to_host: Callable[[str], str],
        blob_source: Callable[[str], bytes | None],
        chat_reply: ChatReply | None = None,
        python_hook: PythonHook | None = None,
        ready_delay: float = 0.01,
        one_cpu: bool = False,
    ) -> None:
        self._blob_root = blob_root
        self._blob_root.mkdir(parents=True, exist_ok=True)
        self._container_to_host = container_to_host
        self._blob_source = blob_source
        self._chat_reply = chat_reply
        self._python_hook = python_hook
        self._ready_delay = ready_delay
        self._one_cpu = one_cpu
        self._lock = threading.Lock()
        self._tasks: dict[str, _Task] = {}
        self._workflows: dict[str, list[str]] = {}
        self._workflow_submitted: dict[str, str] = {}
        self._next = 0
        self._cpu_owner: _Task | None = None
        self.reservation_conflicts: list[tuple[str, str]] = []
        self.workflow_submissions: list[dict[str, Any]] = []
        self.chat_requests: list[dict[str, Any]] = []
        self.stop_calls: list[str] = []
        self.cancel_calls: list[str] = []
        self.child_errors: list[str] = []
        self._server = _Server(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- worker listing -------------------------------------------------------

    def _worker(self, worker_id: str) -> dict[str, Any]:
        if worker_id == GPU_WORKER:
            worker = WorkerInfo(
                id=GPU_WORKER,
                alias=GPU_WORKER,
                namespace="default",
                cluster="local",
                node_id="node-gpu",
                node_alias="node-gpu",
                status="IDLE",
                hardware=WorkerHardware(
                    cpu=CPUInfo(logical_cores=16),
                    memory=MemoryInfo(total_bytes=256 * 1024**3),
                    gpu=GpuPlatformInfo(
                        devices=[
                            GpuInfo(
                                name="H200",
                                memory_total_bytes=140 * 1024**3,
                                memory_fraction=1.0,
                            )
                        ]
                    ),
                ),
                capabilities=WorkerCapabilities(
                    supported_task_types=frozenset(
                        {TaskType.INFERENCE, TaskType.PYTHON, "serve"}
                    )
                ),
            )
        else:
            worker = WorkerInfo(
                id=CPU_WORKER,
                alias=CPU_WORKER,
                namespace="default",
                cluster="local",
                node_id="node-cpu",
                node_alias="node-cpu",
                status="IDLE",
                hardware=WorkerHardware(
                    cpu=CPUInfo(logical_cores=16),
                    memory=MemoryInfo(total_bytes=64 * 1024**3),
                ),
                capabilities=WorkerCapabilities(
                    supported_task_types=frozenset({TaskType.PYTHON})
                ),
                ssh_limits=SSHLimits(max_cpu_cores=8, max_memory_bytes=32 * 1024**3),
            )
        return worker.model_dump(mode="json")

    # -- HTTP handler ---------------------------------------------------------

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length else b""

            def _send(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parts = urlsplit(self.path)
                path = parts.path
                query = parse_qs(parts.query)
                if path == "/api/v1/workers":
                    self._send(
                        200,
                        [stand_in._worker(GPU_WORKER), stand_in._worker(CPU_WORKER)],
                    )
                    return
                if path.startswith("/api/v1/workers/"):
                    worker_id = path.rsplit("/", 1)[-1]
                    if worker_id not in (GPU_WORKER, CPU_WORKER):
                        self._send(404, {"detail": "worker not found"})
                        return
                    self._send(200, stand_in._worker(worker_id))
                    return
                if path == "/api/v1/workflows":
                    self._send(200, stand_in._list_workflows())
                    return
                if path.startswith("/api/v1/workflows/"):
                    workflow_id = path.rsplit("/", 1)[-1]
                    info = stand_in._workflow_info(workflow_id)
                    if info is None:
                        self._send(404, {"detail": "workflow not found"})
                        return
                    self._send(200, info)
                    return
                if path == "/api/v1/tasks/changes":
                    filtered = query.get("workflow_id", [None])[0]
                    self._send(200, stand_in._task_changes(filtered))
                    return
                if path.startswith("/api/v1/tasks/"):
                    task_id = path.rsplit("/", 1)[-1]
                    info = stand_in._task_info(task_id)
                    if info is None:
                        self._send(404, {"detail": "task not found"})
                        return
                    self._send(200, info)
                    return
                if path.startswith("/api/v1/results/"):
                    task_id = path.rsplit("/", 1)[-1]
                    result = stand_in._result(task_id)
                    if result is None:
                        self._send(404, {"detail": "result not found"})
                        return
                    self._send(200, result)
                    return
                if path.startswith("/api/v1/serve/tasks/") and path.endswith(
                    "/v1/models"
                ):
                    task_id = path.split("/")[5]
                    status, payload = stand_in._models(task_id, self.headers)
                    self._send(status, payload)
                    return
                self._send(404, {"detail": "not found"})

            def do_POST(self) -> None:
                raw = self._body()
                parts = urlsplit(self.path)
                path = parts.path
                if path == "/api/v1/workflows":
                    status, payload = stand_in._submit_workflow(raw)
                    self._send(status, payload)
                    return
                if path.startswith("/api/v1/serve/tasks/") and path.endswith(
                    "/chat/completions"
                ):
                    task_id = path.split("/")[5]
                    status, payload = stand_in._chat(task_id, self.headers, raw)
                    self._send(status, payload)
                    return
                if path.startswith("/api/v1/tasks/") and path.endswith("/stop"):
                    task_id = path.split("/")[4]
                    stand_in._stop(task_id)
                    self._send(200, {"ok": True})
                    return
                if path.startswith("/api/v1/workflows/") and path.endswith("/cancel"):
                    workflow_id = path.split("/")[4]
                    info = stand_in._cancel(workflow_id)
                    if info is None:
                        self._send(404, {"detail": "workflow not found"})
                        return
                    self._send(200, info)
                    return
                self._send(404, {"detail": "not found"})

        return Handler

    # -- workflows and tasks --------------------------------------------------

    def _submit_workflow(self, raw: bytes) -> tuple[int, dict[str, Any]]:
        workflow = yaml.safe_load(raw)
        if not isinstance(workflow, dict):
            return 422, {"detail": "workflow must be a mapping"}
        metadata = workflow.get("metadata", {})
        annotations = metadata.get("annotations", {})
        schedule_hint = annotations.get("schedule_hint", {})
        spec = workflow.get("spec", {})
        with self._lock:
            self._next += 1
            workflow_id = f"wf-{self._next}"
            submitted_at = datetime.now(UTC).isoformat()
            self._workflow_submitted[workflow_id] = submitted_at
            created: list[_Task] = []
            if isinstance(spec.get("graph"), dict):
                nodes = spec["graph"].get("nodes", [])
                for node in nodes:
                    self._next += 1
                    task = _Task(
                        task_id=f"tsk-{self._next}",
                        workflow_id=workflow_id,
                        node_name=str(node["name"]),
                        spec=node.get("spec", {}),
                        raw=node,
                        deps=list(node.get("dependsOn") or []),
                    )
                    self._tasks[task.task_id] = task
                    created.append(task)
            else:
                stages = spec.get("stages", [])
                for stage in stages:
                    self._next += 1
                    task = _Task(
                        task_id=f"tsk-{self._next}",
                        workflow_id=workflow_id,
                        node_name=str(stage.get("name")),
                        spec=stage.get("spec", {}),
                        raw=stage,
                        deps=[],
                    )
                    self._tasks[task.task_id] = task
                    created.append(task)
            self._workflows[workflow_id] = [t.task_id for t in created]
            self.workflow_submissions.append(
                {
                    "workflow_id": workflow_id,
                    "workflow": workflow,
                    "task_ids": [t.task_id for t in created],
                    "schedule_hint": schedule_hint,
                }
            )
            response = {
                "ok": True,
                "workflow_id": workflow_id,
                "count": len(created),
                "tasks": [{"task_id": t.task_id} for t in created],
            }
        for task in created:
            self._maybe_dispatch(task)
        return 200, response

    def _maybe_dispatch(self, task: _Task) -> None:
        with self._lock:
            if task.status != "PENDING" or task.stopped:
                return
        spec = task.spec
        task_type = spec.get("taskType")
        if task_type == "serve":
            with self._lock:
                task.status = "DISPATCHED"
                task.dispatched = True
                task.serve_ready = True
                task.result = {
                    "task_type": "serve",
                    "ok": True,
                    "model": task.serve_model,
                    "port": 8000,
                }
            return
        # python task: wait for all dependencies to reach DONE
        with self._lock:
            for dep_node in task.deps:
                dep = self._task_by_node(task.workflow_id, dep_node)
                if dep is None or dep.status != "DONE":
                    return
            hook = self._python_hook
        if hook is not None:
            answer = hook(task.node_name, task.spec, self)
            if answer is not None:
                rc, payload = answer
                with self._lock:
                    if rc == 0:
                        task.status = "DONE"
                        task.result = (
                            payload
                            if isinstance(payload, dict) and "task_type" in payload
                            else _python_result(
                                payload if isinstance(payload, list) else []
                            )
                        )
                    else:
                        task.status = "FAILED"
                        task.error = str(payload)
                self._finish_task(task)
                return
        with self._lock:
            if task.status != "PENDING" or task.stopped:
                return
            if self._one_cpu:
                owner = self._cpu_owner
                if owner is not None and owner is not task:
                    conflict = (task.task_id, owner.task_id)
                    if conflict not in self.reservation_conflicts:
                        self.reservation_conflicts.append(conflict)
                    return
                self._cpu_owner = task
            task.status = "DISPATCHED"
            task.dispatched = True
        task.thread = threading.Thread(
            target=self._run_python_task, args=(task,), daemon=True
        )
        task.thread.start()

    def _finish_task(self, task: _Task) -> None:
        """Release a terminal task's CPU and wake every eligible PENDING task."""
        with self._lock:
            if self._cpu_owner is task:
                self._cpu_owner = None
            pending = [
                candidate
                for candidate in self._tasks.values()
                if candidate.status == "PENDING" and not candidate.stopped
            ]
        for candidate in pending:
            self._maybe_dispatch(candidate)

    def _task_by_node(self, workflow_id: str, node_name: str) -> _Task | None:
        for task in self._tasks.values():
            if task.workflow_id == workflow_id and task.node_name == node_name:
                return task
        return None

    def _task_by_id(self, task_id: str) -> _Task | None:
        return self._tasks.get(task_id)

    def _run_python_task(self, task: _Task) -> None:
        try:
            if task.spec.get("code") is None:
                raise RuntimeError("python task has no code")
            if task.spec.get("taskType") == "python" and task.node_name.startswith(
                "row-python-"
            ):
                self._run_row_child(task)
                return
            items = self._execute_python_node(task)
            with self._lock:
                if task.status not in ("FAILED", "CANCELLED"):
                    task.status = "DONE"
                task.result = _python_result(items)
        except BaseException as exc:
            with self._lock:
                if task.status not in ("FAILED", "CANCELLED"):
                    task.status = "FAILED"
                task.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._finish_task(task)

    def _prepare_code(self, spec: dict[str, Any]) -> str:
        code = spec["code"]
        for blob in spec.get("blobs", []) or []:
            mount = str(blob.get("mountPath", ""))
            local = self._materialize_blob(mount, blob)
            code = code.replace(mount, str(local))
        return code

    def _materialize_blob(self, mount: str, blob: dict[str, Any]) -> Path:
        """Fetch the blob by its published URL, as the worker does.

        The stand-in resolves the URL's object name against the blobs that
        were actually written, and verifies the published SHA-256.
        """
        url = str(blob.get("url", ""))
        marker = "/blobs/"
        if marker not in url:
            raise RuntimeError(f"blob for mount {mount!r} has no blob URL: {url!r}")
        object_name = unquote(url.split(marker, 1)[1])
        body = self._blob_source(object_name)
        if not isinstance(body, bytes):
            raise RuntimeError(f"blob {object_name!r} was not published")
        digest = hashlib.sha256(body).hexdigest()
        if digest != blob.get("sha256"):
            raise RuntimeError(
                f"blob {object_name!r} digest {digest} does not match"
                f" {blob.get('sha256')}"
            )
        local = self._blob_root / "fetched" / f"{digest}-{Path(mount).name}"
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():
            local.write_bytes(body)
        return local

    def _execute_python_node(self, task: _Task) -> list[Any]:
        code = self._prepare_code(task.spec)
        inputs: dict[str, str] = {}
        for entry in task.spec.get("inputs", []) or []:
            stage = str(entry["stage"])
            dep = self._task_by_node(task.workflow_id, stage)
            if dep is None or dep.result is None:
                raise RuntimeError(f"stage {stage!r} has no result")
            stage_dir = self._blob_root / "stages" / task.task_id / stage
            stage_dir.mkdir(parents=True, exist_ok=True)
            result = dep.result
            if (
                isinstance(result, dict)
                and "value" in result
                and isinstance(result.get("value"), dict)
            ):
                items = result["value"].get("items")
            else:
                items = result.get("items")
            envelope = {
                "task_id": dep.task_id,
                "result": (
                    {"items": items if isinstance(items, list) else []}
                    if isinstance(items, list)
                    else {"items": []}
                ),
            }
            (stage_dir / "results.json").write_text(
                json.dumps(envelope), encoding="utf-8"
            )
            inputs[stage] = str(stage_dir)
        namespace: dict[str, Any] = {"__name__": "__flowmesh_task__"}
        exec(compile(code, f"<task:{task.node_name}>", "exec"), namespace)
        entrypoint = task.spec.get("entrypoint", "main")
        output = namespace[entrypoint](inputs)
        if not isinstance(output, dict) or not isinstance(output.get("items"), list):
            raise RuntimeError(f"python task {task.node_name} returned {type(output)}")
        return list(output["items"])

    def _run_row_child(self, task: _Task) -> None:
        code = self._prepare_code(task.spec)
        # translate container-side socket path to host path
        for container_root in ("/mnt/ll-row",):
            host = self._container_to_host(f"{container_root}/bridge.sock")
            code = code.replace(f"{container_root}/bridge.sock", host)
        namespace: dict[str, Any] = {"__name__": "__row_python_child__"}
        try:
            exec(compile(code, "<row_python_child>", "exec"), namespace)
            namespace["main"]({})
            with self._lock:
                if task.status not in ("FAILED", "CANCELLED"):
                    task.status = "DONE"
                task.result = _python_result([])
        except BaseException as exc:
            self.child_errors.append(f"{type(exc).__name__}: {exc}")
            with self._lock:
                if task.status not in ("CANCELLED",):
                    task.status = "FAILED"
                task.error = f"{type(exc).__name__}: {exc}"

    def _dispatch_dependents(self, task: _Task) -> None:
        if task.status != "DONE":
            return
        for candidate in list(self._tasks.values()):
            if (
                candidate.workflow_id == task.workflow_id
                and candidate.deps
                and (candidate.status == "PENDING" and task.node_name in candidate.deps)
            ):
                all_done = True
                with self._lock:
                    for dep_node in candidate.deps:
                        dep = self._task_by_node(candidate.workflow_id, dep_node)
                        if dep is None or dep.status != "DONE":
                            all_done = False
                            break
                if all_done:
                    self._maybe_dispatch(candidate)

    def _stop(self, task_id: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            self.stop_calls.append(task_id)
            if task is None:
                return
            task.stopped = True
            if task.status in ("PENDING", "DISPATCHED"):
                task.status = (
                    "DONE" if task.spec.get("taskType") == "serve" else "CANCELLED"
                )
        if task is not None and task.thread is not None:
            task.thread.join(timeout=10.0)
        if task is not None:
            self._finish_task(task)

    def _cancel(self, workflow_id: str) -> dict[str, Any] | None:
        cancelled: list[_Task] = []
        with self._lock:
            if workflow_id not in self._workflows:
                return None
            self.cancel_calls.append(workflow_id)
            for task_id in self._workflows[workflow_id]:
                task = self._tasks[task_id]
                task.stopped = True
                if task.status in ("PENDING", "DISPATCHED"):
                    task.status = "CANCELLED"
                    cancelled.append(task)
            info = self._workflow_info_locked(workflow_id)
        for task in cancelled:
            self._finish_task(task)
        return info

    # -- read models ----------------------------------------------------------

    def _workflow_info_locked(self, workflow_id: str) -> dict[str, Any]:
        task_ids = self._workflows[workflow_id]
        tasks = [self._tasks[t] for t in task_ids]
        statuses = {t.status for t in tasks}
        if statuses <= {"DONE"}:
            status = "COMPLETED"
        elif statuses & {"FAILED"}:
            status = "FAILED"
        elif statuses & {"CANCELLED"} and not (statuses & {"PENDING", "DISPATCHED"}):
            status = "CANCELLED"
        else:
            status = "RUNNING"
        return {
            "workflow_id": workflow_id,
            "task_ids": task_ids,
            "submitted_at": self._workflow_submitted.get(workflow_id, ""),
            "updated_at": self._workflow_submitted.get(workflow_id, ""),
            "status": status,
            "dispatched_tasks": [
                t.task_id for t in tasks if t.dispatched or t.status == "DONE"
            ],
            "completed_tasks": [t.task_id for t in tasks if t.status == "DONE"],
            "failed_tasks": [t.task_id for t in tasks if t.status == "FAILED"],
            "cancelled_tasks": [t.task_id for t in tasks if t.status == "CANCELLED"],
        }

    def _workflow_info(self, workflow_id: str) -> dict[str, Any] | None:
        with self._lock:
            if workflow_id not in self._workflows:
                return None
            return self._workflow_info_locked(workflow_id)

    def _list_workflows(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                self._workflow_info_locked(wid) for wid in reversed(self._workflows)
            ]

    def _task_changes(self, workflow_id: str | None) -> dict[str, Any]:
        with self._lock:
            rows = []
            for task in self._tasks.values():
                if workflow_id is not None and task.workflow_id != workflow_id:
                    continue
                rows.append(
                    {
                        "task_id": task.task_id,
                        "workflow_id": task.workflow_id,
                        "status": task.status,
                        "graph_node_name": task.node_name,
                        "error": task.error,
                    }
                )
            return {"rows": rows, "next_cursor": "c1", "has_more": False}

    def _task_info(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            latest = None
            if task.spec.get("taskType") == "serve" and task.serve_ready:
                latest = {
                    "serve": {
                        "mode": "proxy",
                        "host": "127.0.0.1",
                        "port": self._server.server_port,
                        "api_key": task.serve_key,
                        "model": task.serve_model,
                    }
                }
            return {
                "task_id": task.task_id,
                "workflow_id": task.workflow_id,
                "owner_id": "owner",
                "org_id": "org",
                "supplier_id": "supplier",
                "source": "",
                "task": task.raw,
                "status": task.status,
                "submitted_at": self._workflow_submitted.get(task.workflow_id, ""),
                "submitted_ts": 1.0,
                "usages": [],
                "attempts": 1,
                "max_attempts": 3,
                "load": 0,
                "depends_on": list(task.deps),
                "pending_dependencies": [],
                "dependents": [],
                "completed": task.status == "DONE",
                "failed": task.status == "FAILED",
                "error": task.error,
                "last_error": task.error,
                "graph_node_name": task.node_name,
                "latest_update": latest,
            }

    def _result(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.result is None or task.status != "DONE":
                return None
            return task.result

    # -- serve proxy and test-only model -------------------------------------

    def _models(self, task_id: str, headers: Any) -> tuple[int, dict[str, Any]]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or not task.serve_ready or task.stopped:
                return 404, {"detail": "not found"}
            key = task.serve_key
            model = task.serve_model
        if headers.get("Authorization") != f"Bearer {key}":
            return 401, {"detail": "bad key"}
        return 200, {"data": [{"id": model}]}

    def _chat(
        self, task_id: str, headers: Any, raw: bytes
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or not task.serve_ready or task.stopped:
                return 409, {"detail": "serve task is not running"}
            key = task.serve_key
        if headers.get("Authorization") != f"Bearer {key}":
            return 401, {"detail": "bad key"}
        body = json.loads(raw) if raw else {}
        with self._lock:
            task.chat_calls += 1
            n = task.chat_calls
            self.chat_requests.append({"task_id": task_id, "n": n, "body": body})
        if self._chat_reply is not None:
            return self._chat_reply(n, body)
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": f"r{n}"}}],
            "usage": {"prompt_tokens": 5 + n, "completion_tokens": 2},
        }
