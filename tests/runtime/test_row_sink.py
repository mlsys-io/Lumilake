"""Combined row step sink: chat steps to the serve client, Python to the child."""

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from flowmesh.models.tasks import TaskInfo

from lumilake_server.common import GenerationConfig
from lumilake_server.runtime.row_serve import (
    DirectAccess,
    ServeChatSink,
    ServeTaskHandle,
)
from lumilake_server.runtime.row_sink import RowStepSink
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepMessage,
    StepOutcome,
    StepResult,
    StepUsage,
)

_KEY = "secret-serve-key"
_MODEL = "Qwen/Qwen3.8-27B-FP8"


class _StandInServer:
    def __init__(self) -> None:
        self.calls = 0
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
                if length:
                    self.rfile.read(length)
                stand_in.calls += 1
                n = stand_in.calls
                self._send(
                    200,
                    {
                        "choices": [
                            {"message": {"role": "assistant", "content": f"r{n}"}}
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                    },
                )

        return Handler

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def stand_in() -> Iterator[_StandInServer]:
    server = _StandInServer()
    yield server
    server.close()


def _info(status: str, serve: dict[str, Any] | None = None) -> TaskInfo:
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
            "latest_update": {"serve": serve} if serve else None,
        }
    )


class _Lifecycle:
    def __init__(self, stand_in: _StandInServer) -> None:
        self._stand_in = stand_in
        self.retrieves = 0
        self.stopped = False

    async def start(self, node_name: str) -> ServeTaskHandle:
        return ServeTaskHandle(workflow_id="wf-1", task_id="tsk-1")

    async def retrieve(self, task_id: str) -> TaskInfo:
        self.retrieves += 1
        if self.stopped:
            return _info("DONE")
        return _info(
            "DISPATCHED",
            {
                "mode": "direct",
                "host": "127.0.0.1",
                "port": self._stand_in.port,
                "api_key": _KEY,
                "model": _MODEL,
            },
        )

    async def stop(self, task_id: str) -> None:
        self.stopped = True


class _FakePythonSink:
    def __init__(self) -> None:
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self.closed = False
        self.release: asyncio.Queue[StepResult] = asyncio.Queue()
        self.read_error: BaseException | None = None
        self.reads = 0

    def submit(self, step: PythonStep) -> None:
        if self.closed:
            raise RuntimeError("python sink closed")
        self.submitted.append(step)

    async def next_result(self) -> StepResult:
        self.reads += 1
        if self.read_error is not None and self.reads > 1:
            raise self.read_error
        return await self.release.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        self.closed = True


def _key(step_id: str, position: int = 0) -> StepKey:
    return StepKey(
        generation=1,
        repeat_id="rep",
        position=position,
        attempt=0,
        iteration=0,
        step_id=step_id,
        occurrence=0,
    )


def _chat(position: int = 0) -> ChatStep:
    return ChatStep(
        key=_key("chat", position),
        messages=(StepMessage(role="user", content="p"),),
        seed=None,
    )


def _python(step_id: str = "py") -> PythonStep:
    return PythonStep(key=_key(step_id), inputs=([1],))


def _settings() -> dict[str, GenerationConfig]:
    return {"chat": GenerationConfig(model=_MODEL, temperature=1.0)}


def _sink(stand_in: _StandInServer, python_sink: _FakePythonSink) -> RowStepSink:
    chat = ServeChatSink(
        lifecycle=_Lifecycle(stand_in),
        access=DirectAccess(),
        settings=_settings(),
        poll_interval=0.005,
        stop_timeout=2.0,
    )
    return RowStepSink(chat, lambda: python_sink)


@pytest.mark.asyncio
async def test_chat_step_goes_to_serve_and_python_to_child(
    stand_in: _StandInServer,
) -> None:
    python_sink = _FakePythonSink()
    sink = _sink(stand_in, python_sink)
    sink.submit(_chat(1))
    sink.submit(_python("py1"))
    assert python_sink.submitted == [_python("py1")]
    chat_result = await sink.next_result()
    assert chat_result.outcome is StepOutcome.SUCCEEDED
    assert chat_result.value == ["r1"]
    assert chat_result.usage == StepUsage(prompt_tokens=5, completion_tokens=2)
    python_sink.release.put_nowait(
        StepResult(
            key=_key("py1"),
            outcome=StepOutcome.SUCCEEDED,
            value=[7],
            usage=None,
            error=None,
        )
    )
    py_result = await sink.next_result()
    assert py_result.key == _key("py1")
    assert py_result.value == [7]
    assert sink.submitted == 2
    assert sink.settled == 2
    await sink.close()
    assert python_sink.closed


@pytest.mark.asyncio
async def test_python_first_then_chat_complete_in_completion_order(
    stand_in: _StandInServer,
) -> None:
    python_sink = _FakePythonSink()
    sink = _sink(stand_in, python_sink)
    sink.submit(_python("py1"))
    sink.submit(_chat(1))
    python_sink.release.put_nowait(
        StepResult(
            key=_key("py1"),
            outcome=StepOutcome.SUCCEEDED,
            value=[3],
            usage=None,
            error=None,
        )
    )
    first = await sink.next_result()
    assert first.key.step_id == "py1"
    second = await sink.next_result()
    assert second.key.step_id == "chat"
    await sink.close()


@pytest.mark.asyncio
async def test_cancel_routes_to_owning_side(stand_in: _StandInServer) -> None:
    python_sink = _FakePythonSink()
    sink = _sink(stand_in, python_sink)
    sink.submit(_python("py1"))
    sink.cancel(_key("py1"))
    assert python_sink.cancelled == [_key("py1")]
    python_sink.release.put_nowait(
        StepResult(
            key=_key("py1"),
            outcome=StepOutcome.FAILED,
            value=[],
            usage=None,
            error="cancelled",
        )
    )
    assert (await sink.next_result()).outcome is StepOutcome.FAILED
    await sink.close()


@pytest.mark.asyncio
async def test_duplicate_submit_and_close_unsettled_refused(
    stand_in: _StandInServer,
) -> None:
    python_sink = _FakePythonSink()
    sink = _sink(stand_in, python_sink)
    sink.submit(_python("py1"))
    with pytest.raises(ValueError, match="already open"):
        sink.submit(_python("py1"))
    with pytest.raises(RuntimeError, match="unsettled"):
        await sink.close()
    # Close cancels the pump and closes the services even when it raises.
    assert python_sink.closed
    with pytest.raises(RuntimeError, match="closed"):
        sink.submit(_python("py2"))
    assert not sink.pumps


@pytest.mark.asyncio
async def test_python_reader_failure_raises_after_earlier_results(
    stand_in: _StandInServer,
) -> None:
    python_sink = _FakePythonSink()
    sink = _sink(stand_in, python_sink)
    python_sink.read_error = OSError("python reader died")
    sink.submit(_python("py1"))
    sink.submit(_python("py2"))
    python_sink.release.put_nowait(
        StepResult(
            key=_key("py1"),
            outcome=StepOutcome.SUCCEEDED,
            value=[1],
            usage=None,
            error=None,
        )
    )
    first = await asyncio.wait_for(sink.next_result(), 5.0)
    assert first.key == _key("py1")
    assert first.outcome is StepOutcome.SUCCEEDED
    with pytest.raises(RuntimeError, match="python reader failed"):
        await asyncio.wait_for(sink.next_result(), 5.0)
    with pytest.raises(RuntimeError, match="python reader failed"):
        await asyncio.wait_for(sink.next_result(), 5.0)
    assert python_sink.submitted == [_python("py1"), _python("py2")]


@pytest.mark.asyncio
async def test_chat_reader_failure_raises_after_earlier_results(
    stand_in: _StandInServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    python_sink = _FakePythonSink()
    sink = _sink(stand_in, python_sink)
    chat = sink._chat
    assert chat is not None
    reads = 0

    async def raising() -> StepResult:
        nonlocal reads
        reads += 1
        if reads > 1:
            raise OSError("chat reader died")
        return StepResult(
            key=_key("chat", 1),
            outcome=StepOutcome.SUCCEEDED,
            value=["ok"],
            usage=None,
            error=None,
        )

    monkeypatch.setattr(chat, "next_result", raising)
    sink.submit(_chat(1))
    sink.submit(_chat(2))
    first = await asyncio.wait_for(sink.next_result(), 5.0)
    assert first.key == _key("chat", 1)
    with pytest.raises(RuntimeError, match="chat reader failed"):
        await asyncio.wait_for(sink.next_result(), 5.0)
    assert sink.submitted == 2
    with pytest.raises(RuntimeError):
        await sink.close()
    assert not sink.pumps


@pytest.mark.asyncio
async def test_failed_submit_leaves_no_open_key_or_count(
    stand_in: _StandInServer,
) -> None:
    class _RejectingPythonSink(_FakePythonSink):
        def __init__(self) -> None:
            super().__init__()
            self.refuse = True

        def submit(self, step: PythonStep) -> None:
            if self.refuse:
                raise RuntimeError("python refused")
            super().submit(step)

    python_sink = _RejectingPythonSink()
    sink = _sink(stand_in, python_sink)
    with pytest.raises(RuntimeError, match="python refused"):
        sink.submit(_python("py1"))
    assert sink.submitted == 0
    python_sink.refuse = False
    sink.submit(_python("py1"))
    assert python_sink.submitted == [_python("py1")]
    assert sink.submitted == 1
    with pytest.raises(ValueError, match="already open"):
        sink.submit(_python("py1"))


class _ReopenPythonSink(_FakePythonSink):
    async def close(self) -> None:
        await super().close()


@pytest.mark.asyncio
async def test_release_python_closes_only_the_python_side_and_reopens_fresh(
    stand_in: _StandInServer,
) -> None:
    created: list[_FakePythonSink] = []

    class _Factory:
        def __call__(self) -> _FakePythonSink:
            sink = _FakePythonSink()
            created.append(sink)
            return sink

    chat = ServeChatSink(
        lifecycle=_Lifecycle(stand_in),
        access=DirectAccess(),
        settings=_settings(),
        poll_interval=0.005,
        stop_timeout=2.0,
    )
    sink = RowStepSink(chat, _Factory())
    sink.submit(_chat(1))
    sink.submit(_python("py1"))
    created[0].release.put_nowait(
        StepResult(
            key=_key("py1"),
            outcome=StepOutcome.SUCCEEDED,
            value=[1],
            usage=None,
            error=None,
        )
    )
    settled = {
        (await sink.next_result()).key.step_id,
        (await sink.next_result()).key.step_id,
    }
    assert settled == {"chat", "py1"}
    await sink.release_python()
    assert created[0].closed
    assert sink.pumps == 1
    sink.submit(_python("py2"))
    assert len(created) == 2
    created[1].release.put_nowait(
        StepResult(
            key=_key("py2"),
            outcome=StepOutcome.SUCCEEDED,
            value=[2],
            usage=None,
            error=None,
        )
    )
    assert (await sink.next_result()).key.step_id == "py2"
    await sink.close()


@pytest.mark.asyncio
async def test_release_python_refuses_while_a_step_is_unsettled(
    stand_in: _StandInServer,
) -> None:
    python_sink = _FakePythonSink()
    sink = _sink(stand_in, python_sink)
    sink.submit(_python("py1"))
    with pytest.raises(RuntimeError, match="unsettled"):
        await sink.release_python()
    assert not python_sink.closed
    python_sink.release.put_nowait(
        StepResult(
            key=_key("py1"),
            outcome=StepOutcome.SUCCEEDED,
            value=[1],
            usage=None,
            error=None,
        )
    )
    await sink.next_result()
    await sink.release_python()
    assert python_sink.closed
    await sink.close()


@pytest.mark.asyncio
async def test_failed_release_blocks_the_next_submit_and_close(
    stand_in: _StandInServer,
) -> None:
    class _FailingClose(_FakePythonSink):
        async def close(self) -> None:
            self.closed = True
            raise RuntimeError("python close failed")

    python_sink = _FailingClose()
    sink = _sink(stand_in, python_sink)
    sink.submit(_python("py1"))
    python_sink.release.put_nowait(
        StepResult(
            key=_key("py1"),
            outcome=StepOutcome.SUCCEEDED,
            value=[1],
            usage=None,
            error=None,
        )
    )
    await sink.next_result()
    with pytest.raises(RuntimeError, match="python close failed"):
        await sink.release_python()
    with pytest.raises(RuntimeError, match="python close failed"):
        sink.submit(_python("py2"))
    with pytest.raises(RuntimeError, match="python close failed"):
        await sink.close()


@pytest.mark.asyncio
async def test_cancelled_release_blocks_the_next_submit_and_close(
    stand_in: _StandInServer,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class _SlowClose(_FakePythonSink):
        async def close(self) -> None:
            started.set()
            await release.wait()
            self.closed = True

    python_sink = _SlowClose()
    sink = _sink(stand_in, python_sink)
    sink.submit(_python("py1"))
    python_sink.release.put_nowait(
        StepResult(
            key=_key("py1"),
            outcome=StepOutcome.SUCCEEDED,
            value=[1],
            usage=None,
            error=None,
        )
    )
    await sink.next_result()
    task = asyncio.create_task(sink.release_python())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(asyncio.CancelledError):
        sink.submit(_python("py2"))
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await sink.close()
    assert python_sink.closed
