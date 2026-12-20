"""End-to-end CPU test of the serve sink through the real FlowMesh SDK.

A local stand-in FlowMesh server answers the SDK's workflow, task and
serve-proxy endpoints and validates the submitted serve workflow with the
pinned FlowMesh parser when that worktree is present. A stand-in model behind
the proxy answers the model check and chats. The sink is built with
``for_flowmesh`` and driven through the real ``AsyncFlowMesh`` SDK over HTTP.
"""

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from flowmesh import AsyncFlowMesh

from lumilake_server.common import GenerationConfig
from lumilake_server.runtime.row_serve import (
    MAX_OPEN_CHAT_CALLS,
    PROBE_VLLM_FLAGS,
    DirectAccess,
    ProxyAccess,
    ServeAccessMode,
    ServeChatSink,
    ServeTaskSpec,
)
from lumilake_server.runtime.row_steps import (
    ChatStep,
    StepKey,
    StepMessage,
    StepOutcome,
)

_MODEL = "Qwen/Qwen3.8-27B-FP8"
_WORKER = "wkr-gpu-1"
_KEY = "worker-generated-key"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_FLOWMESH_SRC = Path(
    os.environ.get(
        "ROW_SERVE_FLOWMESH_SRC",
        str(_REPO_ROOT.parent / "FlowMesh-row-settlement" / "src"),
    )
)
_FLOWMESH_PY = Path(
    os.environ.get(
        "ROW_SERVE_FLOWMESH_PY",
        str(_REPO_ROOT.parent / "FlowMesh" / ".venv" / "bin" / "python"),
    )
)
_PARSER_CHECK = """
import sys, yaml
from server.task.parser import parse_workflow
workflow = yaml.safe_load(sys.stdin.read())
parsed = parse_workflow(yaml.safe_dump(workflow, sort_keys=False), format="native")
assert len(parsed.tasks) == 1, len(parsed.tasks)
task = parsed.tasks[0].task
stage_spec = workflow["spec"]["stages"][0]["spec"]
assert task.spec.taskType == "serve", task.spec.taskType
assert task.spec.accessMode == stage_spec["accessMode"], task.spec.accessMode
print("parsed")
"""


def _validate_with_pinned_parser(workflow: dict[str, Any]) -> None:
    """Validate a workflow against the pinned FlowMesh parser when available.

    Runs the FlowMesh parser in the FlowMesh venv so its server dependencies
    stay out of this test environment; skips when that venv or worktree is
    absent. Override the locations with ROW_SERVE_FLOWMESH_SRC and
    ROW_SERVE_FLOWMESH_PY.
    """
    if not _FLOWMESH_SRC.is_dir() or not _FLOWMESH_PY.is_file():
        return
    result = subprocess.run(
        [str(_FLOWMESH_PY), "-c", _PARSER_CHECK],
        input=yaml.safe_dump(workflow, sort_keys=False),
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(_FLOWMESH_SRC), "PATH": "/usr/bin:/bin"},
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"FlowMesh parser rejected the workflow:\n{result.stderr}")


class _StandInFlowMesh:
    """Local FlowMesh server stand-in: workflows, tasks and the serve proxy."""

    request_queue_size = MAX_OPEN_CHAT_CALLS

    def __init__(self) -> None:
        self.workflows: dict[str, dict[str, Any]] = {}
        self.tasks: dict[str, dict[str, Any]] = {}
        self.serve_requests: list[dict[str, Any]] = []
        self.stop_calls: list[str] = []
        self.ready_delay = 0.05
        self.api_key = _KEY
        self.mode = "proxy"
        self.model = _MODEL
        self.task_status = "PENDING"
        self.dispatched = False
        self.stopped = False
        self.chat_reply: Callable[[int], tuple[int, dict[str, Any]]] = self._ok
        self.call_count = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.request_queue_size = MAX_OPEN_CHAT_CALLS
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @staticmethod
    def _ok(n: int) -> tuple[int, dict[str, Any]]:
        return (
            200,
            {
                "choices": [{"message": {"role": "assistant", "content": f"r{n}"}}],
                "usage": {"prompt_tokens": 5 + n, "completion_tokens": 2},
            },
        )

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}"

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length else b""

            def _send(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                raw = self._read_body()
                if self.path == "/api/v1/workflows":
                    status, payload = stand_in._submit_workflow(raw)
                    self._send(status, payload)
                    return
                if self.path.startswith("/api/v1/serve/tasks/") and self.path.endswith(
                    "/chat/completions"
                ):
                    status, payload = stand_in._chat(self.path, self.headers, raw)
                    self._send(status, payload)
                    return
                if self.path == "/v1/chat/completions":
                    status, payload = stand_in._chat(self.path, self.headers, raw)
                    self._send(status, payload)
                    return
                if self.path.endswith("/stop"):
                    task_id = self.path.split("/")[-2]
                    stand_in.stop_calls.append(task_id)
                    stand_in.stopped = True
                    self._send(200, {"ok": True})
                    return
                self._send(404, {"detail": "not found"})

            def do_GET(self) -> None:
                if self.path.startswith("/api/v1/tasks/"):
                    task_id = self.path.split("/")[4].split("?")[0]
                    info = stand_in._task_info(task_id)
                    if info is None:
                        self._send(404, {"detail": "not found"})
                        return
                    self._send(200, info)
                    return
                if self.path.startswith("/api/v1/serve/tasks/") or self.path.endswith(
                    "/v1/models"
                ):
                    status, payload = stand_in._models(self.headers)
                    self._send(status, payload)
                    return
                self._send(404, {"detail": "not found"})

        return Handler

    def _submit_workflow(self, raw: bytes) -> tuple[int, dict[str, Any]]:
        workflow = yaml.safe_load(raw)
        _validate_with_pinned_parser(workflow)
        with self._lock:
            workflow_id = f"wf-{len(self.workflows) + 1}"
            task_id = f"tsk-{len(self.tasks) + 1}"
            self.workflows[workflow_id] = workflow
            self.tasks[task_id] = {
                "workflow_id": workflow_id,
                "ready_at": time.monotonic(),
            }
            return (
                200,
                {
                    "ok": True,
                    "workflow_id": workflow_id,
                    "count": 1,
                    "tasks": [{"task_id": task_id}],
                },
            )

    def _task_info(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self.tasks.get(task_id)
            if entry is None:
                return None
            status = self.task_status
            latest = None
            if self.stopped:
                status = "DONE"
            elif (
                status == "PENDING"
                and time.monotonic() >= entry["ready_at"] + self.ready_delay
            ):
                status = "DISPATCHED"
                self.dispatched = True
                latest = {
                    "serve": {
                        "mode": self.mode,
                        "host": "127.0.0.1",
                        "port": self._server.server_port,
                        "api_key": self.api_key,
                        "model": self.model,
                    }
                }
            return {
                "task_id": task_id,
                "workflow_id": entry["workflow_id"],
                "owner_id": "o",
                "org_id": "g",
                "supplier_id": "s",
                "source": "",
                "task": {},
                "status": status,
                "submitted_at": "2026-12-21T00:00:00Z",
                "submitted_ts": 1.0,
                "usages": [],
                "attempts": 1,
                "max_attempts": 3,
                "load": 0,
                "depends_on": [],
                "pending_dependencies": [],
                "dependents": [],
                "completed": status == "DONE",
                "failed": status == "FAILED",
                "latest_update": latest,
            }

    def _models(self, headers: Any) -> tuple[int, dict[str, Any]]:
        if headers.get("Authorization") != f"Bearer {self.api_key}":
            return 401, {"detail": "bad key"}
        return 200, {"data": [{"id": self.model}]}

    def _chat(self, path: str, headers: Any, raw: bytes) -> tuple[int, dict[str, Any]]:
        if self.stopped or not self.dispatched:
            return 409, {"detail": "serve task is not running"}
        if headers.get("Authorization") != f"Bearer {self.api_key}":
            return 401, {"detail": "bad key"}
        with self._lock:
            self.call_count += 1
            n = self.call_count
        body = json.loads(raw) if raw else {}
        self.serve_requests.append(
            {"path": path, "body": body, "auth": headers.get("Authorization")}
        )
        return self.chat_reply(n)


@pytest.fixture
def flowmesh() -> Iterator[_StandInFlowMesh]:
    server = _StandInFlowMesh()
    yield server
    server._server.shutdown()
    server._server.server_close()


def _step(position: int, step_id: str = "chat", seed: int | None = None) -> ChatStep:
    return ChatStep(
        key=StepKey(
            generation=1,
            repeat_id="rep",
            position=position,
            attempt=0,
            iteration=0,
            step_id=step_id,
            occurrence=position,
        ),
        messages=(StepMessage(role="user", content=f"p{position}"),),
        seed=seed,
    )


def _settings() -> dict[str, GenerationConfig]:
    return {
        "chat": GenerationConfig(
            model=_MODEL,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            chat_template_kwargs={"enable_thinking": False},
        )
    }


def _make_sink(
    flowmesh: _StandInFlowMesh, access_mode: ServeAccessMode = ServeAccessMode.PROXY
) -> tuple[ServeChatSink, AsyncFlowMesh]:
    client = httpx.AsyncClient(
        follow_redirects=False,
        timeout=httpx.Timeout(None, connect=5.0),
        limits=httpx.Limits(
            max_connections=MAX_OPEN_CHAT_CALLS,
            max_keepalive_connections=MAX_OPEN_CHAT_CALLS,
        ),
    )
    fm = AsyncFlowMesh(base_url=flowmesh.base, api_key="scheduler-token")
    spec = ServeTaskSpec(
        worker_id=_WORKER, model=_MODEL, vllm=PROBE_VLLM_FLAGS, access_mode=access_mode
    )
    access = (
        ProxyAccess(flowmesh.base)
        if access_mode is ServeAccessMode.PROXY
        else DirectAccess()
    )
    sink = ServeChatSink.for_flowmesh(
        fm,
        spec,
        _settings(),
        access,
        http_client=client,
        poll_interval=0.005,
        stop_timeout=2.0,
    )
    return sink, fm


@pytest.mark.asyncio
async def test_one_serve_task_proxies_chats_and_stops(
    flowmesh: _StandInFlowMesh,
) -> None:
    sink, fm = _make_sink(flowmesh)
    try:
        sink.submit(_step(1, seed=9))
        result = await sink.next_result()
        assert result.outcome is StepOutcome.SUCCEEDED
        assert result.value == ["r1"]
        assert result.usage is not None and result.usage.prompt_tokens == 6
        assert sink.handle is not None and sink.handle.task_id == "tsk-1"
        assert sink.api_key == _KEY
        assert len(flowmesh.workflows) == 1
        workflow = next(iter(flowmesh.workflows.values()))
        spec = workflow["spec"]["stages"][0]["spec"]
        assert spec["taskType"] == "serve"
        assert spec["accessMode"] == "proxy"
        assert "apiKey" not in spec
        hint = workflow["metadata"]["annotations"]["schedule_hint"]
        assert hint["selected_worker"] == {"selected": {"row-serve": _WORKER}}
        assert hint["allow_worker_fallback"] is False
        assert flowmesh.serve_requests[0]["path"] == (
            "/api/v1/serve/tasks/tsk-1/v1/chat/completions"
        )
        assert flowmesh.serve_requests[0]["auth"] == f"Bearer {_KEY}"
        body = flowmesh.serve_requests[0]["body"]
        assert body["model"] == _MODEL
        assert body["stream"] is False
        assert body["temperature"] == 1.0
        assert body["top_p"] == 0.95
        assert body["top_k"] == 20
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["seed"] == 9
        assert body["messages"] == [{"role": "user", "content": "p1"}]
        await sink.close()
        assert flowmesh.stop_calls == ["tsk-1"]
    finally:
        await fm.close()


@pytest.mark.asyncio
async def test_waits_for_ready_update_and_model_check(
    flowmesh: _StandInFlowMesh,
) -> None:
    flowmesh.ready_delay = 0.15
    sink, fm = _make_sink(flowmesh)
    try:
        sink.submit(_step(1))
        result = await sink.next_result()
        assert result.outcome is StepOutcome.SUCCEEDED, result.error
        assert sink.api_key == _KEY
        await sink.close()
    finally:
        await fm.close()


@pytest.mark.asyncio
async def test_two_gathers_share_one_serve_task(flowmesh: _StandInFlowMesh) -> None:
    sink, fm = _make_sink(flowmesh)
    try:
        sink.submit(_step(1))
        first = await sink.next_result()
        sink.submit(_step(2))
        second = await sink.next_result()
        assert first.outcome is StepOutcome.SUCCEEDED
        assert second.outcome is StepOutcome.SUCCEEDED
        texts = [first.value[0], second.value[0]]
        assert all(isinstance(text, str) for text in texts)
        assert sorted(text for text in texts if isinstance(text, str)) == ["r1", "r2"]
        assert len(flowmesh.workflows) == 1
        assert len(flowmesh.tasks) == 1
        await sink.close()
    finally:
        await fm.close()


@pytest.mark.asyncio
async def test_lost_serve_task_after_ready_is_unknown(
    flowmesh: _StandInFlowMesh,
) -> None:
    sink, fm = _make_sink(flowmesh)
    try:
        sink.submit(_step(1))
        assert (await sink.next_result()).outcome is StepOutcome.SUCCEEDED
        flowmesh.stopped = True
        sink.submit(_step(2))
        result = await sink.next_result()
        assert result.outcome is StepOutcome.UNKNOWN
        assert result.error == "chat request returned 409"
        with pytest.raises(RuntimeError, match="ended before stop"):
            await sink.close()
    finally:
        await fm.close()


@pytest.mark.asyncio
async def test_direct_mode_uses_published_host_and_port(
    flowmesh: _StandInFlowMesh,
) -> None:
    flowmesh.mode = "direct"
    sink, fm = _make_sink(flowmesh, ServeAccessMode.DIRECT)
    try:
        sink.submit(_step(1))
        result = await sink.next_result()
        assert result.outcome is StepOutcome.SUCCEEDED, result.error
        workflow = next(iter(flowmesh.workflows.values()))
        spec = workflow["spec"]["stages"][0]["spec"]
        assert spec["accessMode"] == "direct"
        assert sink.api_key == _KEY
        assert flowmesh.serve_requests[0]["path"] == "/v1/chat/completions"
        await sink.close()
        assert flowmesh.stop_calls == ["tsk-1"]
    finally:
        await fm.close()


@pytest.mark.asyncio
async def test_start_failure_fails_every_submit_without_post(
    flowmesh: _StandInFlowMesh,
) -> None:
    flowmesh.model = "another-model"
    sink, fm = _make_sink(flowmesh)
    try:
        sink.submit(_step(1))
        sink.submit(_step(2))
        results = [await sink.next_result(), await sink.next_result()]
        assert all(r.outcome is StepOutcome.FAILED for r in results)
        assert flowmesh.serve_requests == []
        await sink.close()
    finally:
        await fm.close()


@pytest.mark.asyncio
async def test_open_calls_against_flowmesh_all_settle(
    flowmesh: _StandInFlowMesh,
) -> None:
    sink, fm = _make_sink(flowmesh)
    try:
        sink.submit(_step(0))
        assert (await sink.next_result()).outcome is StepOutcome.SUCCEEDED
        for position in range(1, 13):
            sink.submit(_step(position))
        results = [await sink.next_result() for _ in range(12)]
        assert all(r.outcome is StepOutcome.SUCCEEDED for r in results)
        assert len(flowmesh.serve_requests) == 13
        await sink.close()
    finally:
        await fm.close()
