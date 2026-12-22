"""Keyed seeds end to end: controller, generated Python child and chat request."""

import asyncio
import json
import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from flowmesh.models.tasks import TaskInfo

from lumilake_server.common import GenerationConfig
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.constructs import ChatDoc, LambdaDoc
from lumilake_server.parser.keyed_seed import keyed_seed
from lumilake_server.runtime import python_step
from lumilake_server.runtime.row_python import RowPythonPlacement
from lumilake_server.runtime.row_python_sink import LocalHostGate, RowPythonSink
from lumilake_server.runtime.row_repeat import RowRepeatController
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.runtime.row_serve import (
    DirectAccess,
    ServeChatSink,
    ServeTaskHandle,
)
from lumilake_server.runtime.row_sink import RowStepSink
from lumilake_server.runtime.row_steps import (
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
)
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.support.lumid_envs import set_lumid_env

_MODEL = "K/Qwen"
_KEY = "serve-key"


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def now(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class _StandInServe:
    """Local HTTP chat endpoint that records every request body."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def port(self) -> int:
        return int(self._server.server_port)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _send(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.headers.get("Authorization") != f"Bearer {_KEY}":
                    self._send(401, {"detail": "bad key"})
                    return
                self._send(200, {"data": [{"id": _MODEL}]})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b""
                body = json.loads(raw) if raw else {}
                stand_in.requests.append({"path": self.path, "body": body})
                n = len(stand_in.requests)
                self._send(
                    200,
                    {
                        "choices": [
                            {"message": {"role": "assistant", "content": f"r{n}"}}
                        ],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                    },
                )

        return Handler

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _info(status: str, port: int) -> TaskInfo:
    return TaskInfo.model_validate(
        {
            "task_id": "tsk-1",
            "workflow_id": "wf-1",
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
            "latest_update": {
                "serve": {
                    "mode": "direct",
                    "host": "127.0.0.1",
                    "port": port,
                    "api_key": _KEY,
                    "model": _MODEL,
                }
            },
        }
    )


class _ServeLifecycle:
    def __init__(self, serve: _StandInServe) -> None:
        self._serve = serve
        self.stopped = False

    async def start(self, node_name: str) -> ServeTaskHandle:
        return ServeTaskHandle(workflow_id="wf-1", task_id="tsk-1")

    async def retrieve(self, task_id: str) -> TaskInfo:
        if self.stopped:
            return _info("DONE", self._serve.port)
        return _info("DISPATCHED", self._serve.port)

    async def stop(self, task_id: str) -> None:
        self.stopped = True


class _ChildLifecycle:
    """Runs the generated child program in a thread when the task starts."""

    def __init__(self, tmp_path: Path) -> None:
        self._tmp_path = tmp_path
        self._thread: threading.Thread | None = None
        self._status = "PENDING"
        self.started = False
        self.errors: list[str] = []

    async def start(self, workflow: dict[str, Any]) -> Any:
        spec = workflow["spec"]["stages"][0]["spec"]
        source = spec["code"]
        blob = self._tmp_path / "lumilake-runtime.py"
        if not blob.exists():
            blob.write_bytes(python_step.runtime_blob().body)
        source = source.replace(python_step.TASK_RUNTIME_MOUNT, str(blob))

        def run() -> None:
            namespace: dict[str, Any] = {"__name__": "__main__"}
            try:
                exec(compile(source, "<row_python_child>", "exec"), namespace)
                namespace["main"]({})
                self._status = "DONE"
            except BaseException as exc:
                self.errors.append(f"{type(exc).__name__}: {exc}")
                self._status = "FAILED"

        self.started = True
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return _Handle()

    @property
    def status(self) -> str:
        return self._status

    async def retrieve(self, task_id: str) -> Any:
        return _State(self._status)

    async def cancel_workflow(self, workflow_id: str) -> None:
        self._status = "CANCELLED"
        if self._thread is not None:
            self._thread.join(timeout=5)


class _Handle:
    workflow_id = "wf-row"
    task_id = "task-row"


class _State:
    def __init__(self, status: str) -> None:
        self.status = status


@pytest.fixture(autouse=True)
def _lumid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    set_lumid_env(monkeypatch)
    monkeypatch.setattr(
        "lumilake_server.runtime.python_step.get_job_storage",
        lambda: InMemoryJobStorage(),
    )


@pytest.fixture
def serve() -> Iterator[_StandInServe]:
    stand_in = _StandInServe()
    yield stand_in
    stand_in.close()


def _yaml_plan(document: dict[str, Any]) -> RowRepeatPlan:
    graph = parse_yaml_payload(document)[document["name"]]
    (plan,) = graph.row_repeats.values()
    return plan


def _creation_doc() -> dict[str, Any]:
    return {
        "name": "rows",
        "seed": 20261104,
        "inputs": {"Rows": []},
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": "Decide",
                "body": [
                    {
                        "id": "Decide",
                        "op": "LambdaOp",
                        "inputs": ["$in"],
                        "mode": "row",
                        "seed": {
                            "key": {"node": "$in", "path": "items.output.node_id"}
                        },
                        "fn_name": "eligibility",
                        "code": (
                            "def eligibility(row, seed):\n"
                            "    import random\n"
                            "    user = dict(row[0])\n"
                            "    user['seed'] = seed\n"
                            "    user['draw'] = random.Random(seed).random()\n"
                            "    user['eligible'] = (\n"
                            "        not user['message_list']\n"
                            "        and user['draw'] > 0.9\n"
                            "    )\n"
                            "    user['accepted'] = True\n"
                            "    return user\n"
                        ),
                    },
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Create"}],
    }


def _chat_doc() -> dict[str, Any]:
    return {
        "name": "rows",
        "seed": 11,
        "inputs": {"Rows": []},
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": "Finish",
                "body": [
                    {
                        "id": "Say",
                        "op": "LLMChatOp",
                        "inputs": ["$in"],
                        "messages": [{"role": "user", "content": "{p}"}],
                        "rowwise_template": "P:{p}",
                        "rowwise_columns": [
                            {
                                "label": "p",
                                "node": "$in",
                                "path": "items.output.text",
                            }
                        ],
                        "rowwise_seed": {
                            "key": {"node": "$in", "path": "items.output.node_id"}
                        },
                        "config": {"model": _MODEL},
                    },
                    {
                        "id": "Finish",
                        "op": "LambdaOp",
                        "inputs": ["$in", "Say"],
                        "mode": "list",
                        "fn_name": "finish",
                        "code": (
                            "def finish(items):\n"
                            "    row = dict(items[0][0])\n"
                            "    row['reply'] = items[1][0]\n"
                            "    row['accepted'] = True\n"
                            "    return [row]\n"
                        ),
                    },
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Create"}],
    }


def _placement(root: Path) -> RowPythonPlacement:
    return RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(root),
        ipc_container_root=str(root),
    )


def test_controller_to_generated_child_draws_the_keyed_seed(tmp_path: Path) -> None:
    plan = _yaml_plan(_creation_doc())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    assert ids["Decide"] == "rowstep_repeat_rows_Create_6872_Decide_4021"
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    placement = _placement(root)

    async def scenario() -> list[Any]:
        python_sink = RowPythonSink(
            plan,
            placement,
            {},
            _ChildLifecycle(tmp_path),
            LocalHostGate(placement, expected_uid=os.getuid()),
        )
        sink = RowStepSink(None, lambda: python_sink)
        controller = RowRepeatController(plan, sink, _Clock(), {})
        controller.admit([{"node_id": 172, "message_list": []}])
        while not controller.completed:
            result = await asyncio.wait_for(sink.next_result(), 15.0)
            assert result.outcome is StepOutcome.SUCCEEDED, result.error
            controller.on_result(result)
        await sink.close()
        return controller.output or []

    rows = asyncio.run(scenario())
    assert len(rows) == 1
    row = rows[0]
    assert row["seed"] == 1029829618
    assert row["accepted"] is True
    assert row["eligible"] is (row["draw"] > 0.9)


class _LocalPythonSink:
    """Runs a plan's list-mode Lambda steps in process for this test only."""

    def __init__(self, plan: RowRepeatPlan) -> None:
        self._ops = {step.step_id: step.op for step in plan.steps}
        self._results: asyncio.Queue[Any] = asyncio.Queue()

    def submit(self, step: PythonStep) -> None:
        op = self._ops[step.key.step_id]
        if not isinstance(op, LambdaDoc):
            raise AssertionError(f"step {step.key.step_id} is not a LambdaOp")
        namespace: dict[str, Any] = {}
        exec(compile(op.code, step.key.step_id, "exec"), namespace)
        value = namespace[op.fn_name](tuple(step.inputs))
        self._results.put_nowait(
            StepResult(
                key=step.key,
                outcome=StepOutcome.SUCCEEDED,
                value=list(value),
                usage=None,
                error=None,
            )
        )

    async def next_result(self) -> Any:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        return None

    async def close(self) -> None:
        return None


def test_controller_to_serve_body_carries_the_keyed_chat_seed(
    serve: _StandInServe,
) -> None:
    plan = _yaml_plan(_chat_doc())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    # The keyed seed is a pure function of job seed, private step id, one-based
    # iteration and the typed row key with the one-based admission number.
    expected = keyed_seed(11, ids["Say"], 1, [0, 1])
    settings: dict[str, GenerationConfig] = {}
    for step in plan.steps:
        if isinstance(step.op, ChatDoc):
            settings[step.step_id] = step.op.config

    async def scenario() -> tuple[Any, list[dict[str, Any]]]:
        chat = ServeChatSink(
            lifecycle=_ServeLifecycle(serve),
            access=DirectAccess(),
            settings=settings,
            poll_interval=0.005,
            stop_timeout=2.0,
        )
        local = _LocalPythonSink(plan)
        sink = RowStepSink(chat, lambda: local)
        controller = RowRepeatController(plan, sink, _Clock(), {})
        controller.admit([{"node_id": 0, "text": "hi"}])
        while not controller.completed:
            result = await asyncio.wait_for(sink.next_result(), 15.0)
            assert result.outcome is StepOutcome.SUCCEEDED, result.error
            controller.on_result(result)
        await sink.close()
        return controller.output, serve.requests

    output, requests = asyncio.run(scenario())
    assert output is not None and len(output) == 1
    row = output[0]
    assert row["reply"] == "r1"
    assert row["accepted"] is True
    posts = [
        item["body"] for item in requests if item["path"].endswith("/chat/completions")
    ]
    assert len(posts) == 1
    assert posts[0]["messages"] == [{"role": "user", "content": "P:hi"}]
    assert posts[0]["seed"] == expected
