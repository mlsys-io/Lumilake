"""Row Python sink: one child over the framed wire, credits, ledger, close."""

import asyncio
import hashlib
import os
import threading
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest

from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime import python_step
from lumilake_server.runtime.row_python import RowPythonPlacement, RowPythonRefusal
from lumilake_server.runtime.row_python_programs import compile_row_python
from lumilake_server.runtime.row_python_sink import (
    LocalHostGate,
    RowPythonSink,
)
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan, plan_from_repeat
from lumilake_server.runtime.row_serve import MAX_OPEN_CHAT_CALLS
from lumilake_server.runtime.row_steps import (
    OUTSTANDING_CAP,
    PythonStep,
    StepKey,
    StepOutcome,
)
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.support.lumid_envs import set_lumid_env


class _NamespacedStorage(InMemoryJobStorage):
    """An in-memory store whose object names carry a nonempty namespace."""

    def __init__(self, namespace: str) -> None:
        super().__init__()
        self.namespace = namespace.strip("/")

    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        object_name = f"{self.namespace}/{key}"
        self._blobs[object_name] = (data, content_type)
        return object_name


@pytest.fixture(autouse=True)
def _job_storage(monkeypatch: pytest.MonkeyPatch) -> _NamespacedStorage:
    set_lumid_env(monkeypatch)
    storage = _NamespacedStorage("tenant-one")
    monkeypatch.setattr(
        "lumilake_server.runtime.python_step.get_job_storage",
        lambda: storage,
    )
    return storage


_FUNCTIONS = {
    "prompt": (
        "def profile_prompt(rows):\n"
        "    carry, topics = rows\n"
        "    return [{'node_id': r['node_id'], 'text': t, 'topics': list(topics)}"
        " for r, t in zip(carry, topics)]\n"
    ),
    "decide": (
        "def profile_decide(rows):\n"
        "    carry, prompts, topics = rows\n"
        "    return [{'node_id': c['node_id'], 'accepted': bool(p['text']),"
        " 'text': p['text']} for c, p in zip(carry, prompts)]\n"
    ),
}


def _plan() -> RowRepeatPlan:
    document = {
        "name": "t",
        "inputs": {"Touched": [], "TopicStrings": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": "ProfileStep",
                "body": [
                    {
                        "id": "ProfilePrompt",
                        "op": "LambdaOp",
                        "inputs": ["$in", "TopicStrings"],
                        "mode": "list",
                        "fn_name": "profile_prompt",
                        "uses": ["prompt"],
                    },
                    {
                        "id": "ProfileStep",
                        "op": "LambdaOp",
                        "inputs": ["$in", "ProfilePrompt", "TopicStrings"],
                        "mode": "list",
                        "fn_name": "profile_decide",
                        "uses": ["decide"],
                    },
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }
    workflow = read_workflow(document)
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    return plan_from_repeat(
        repeat,
        plan_id="llm_updated",
        input_id="input_touched",
        gather_id="gather_updated",
        invariant_nodes={"TopicStrings": "input_topics"},
    )


def _key(seq: int, step_id: str = "") -> StepKey:
    return StepKey(
        generation=1,
        repeat_id="llm_updated",
        position=seq,
        attempt=0,
        iteration=0,
        step_id=step_id,
        occurrence=0,
    )


class _Handle:
    def __init__(self, workflow_id: str, task_id: str) -> None:
        self.workflow_id = workflow_id
        self.task_id = task_id


class _State:
    def __init__(self, status: str) -> None:
        self.status = status


class _ChildLifecycle:
    """Runs the generated child program in a thread when the task starts."""

    def __init__(self, tmp_path: Path, storage: InMemoryJobStorage) -> None:
        self._tmp_path = tmp_path
        self._storage = storage
        self._thread: threading.Thread | None = None
        self._status = "PENDING"
        self.cancelled: list[str] = []
        self.workflow: dict[str, Any] | None = None
        self.blob_entry: dict[str, Any] | None = None
        self.errors: list[str] = []

    async def start(self, workflow: dict[str, Any]) -> _Handle:
        self.workflow = workflow
        spec = workflow["spec"]["stages"][0]["spec"]
        source = spec["code"]
        entry = spec["blobs"][0]
        self.blob_entry = entry
        url = str(entry["url"])
        object_name = unquote(url.split("/blobs/", 1)[1])
        body, content_type = await self._storage.aget_blob(object_name)
        if content_type != "text/x-python":
            raise RuntimeError(f"unexpected runtime blob type {content_type!r}")
        if hashlib.sha256(body).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"runtime blob {object_name!r} digest mismatch")
        blob = self._tmp_path / "lumilake-runtime.py"
        if not blob.exists():
            blob.write_bytes(body)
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

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return _Handle("wf-row", "task-row")

    @property
    def status(self) -> str:
        return self._status

    async def retrieve(self, task_id: str) -> _State:
        return _State(self._status)

    async def cancel_workflow(self, workflow_id: str) -> None:
        self.cancelled.append(workflow_id)
        self._status = "CANCELLED"
        if self._thread is not None:
            self._thread.join(timeout=5)


class _ScriptedLifecycle:
    """A lifecycle whose child is the test's socket script."""

    def __init__(self) -> None:
        self.status = "IDLE"
        self.workflow: dict[str, Any] | None = None
        self.cancel_calls: list[str] = []

    async def start(self, workflow: dict[str, Any]) -> _Handle:
        self.workflow = workflow
        return _Handle("wf-row", "task-row")

    async def retrieve(self, task_id: str) -> _State:
        return _State(self.status)

    async def cancel_workflow(self, workflow_id: str) -> None:
        self.cancel_calls.append(workflow_id)
        self.status = "CANCELLED"


def _placement(root: Path) -> RowPythonPlacement:
    return RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(root),
        ipc_container_root=str(root),
    )


def _gate(placement: RowPythonPlacement) -> LocalHostGate:
    return LocalHostGate(placement, expected_uid=os.getuid())


def test_one_chain_program_returns_exit_outputs_and_closes_cleanly(
    tmp_path: Path,
    _job_storage: _NamespacedStorage,
) -> None:
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    plan = _plan()
    placement = _placement(root)
    lifecycle = _ChildLifecycle(tmp_path, _job_storage)
    sink = RowPythonSink(
        plan,
        placement,
        {"TopicStrings": ["t1"]},
        lifecycle,
        _gate(placement),
    )

    async def scenario() -> list[Any]:
        entry_id = plan.steps[0].step_id
        step = PythonStep(
            key=_key(0, entry_id),
            inputs=([{"node_id": "n1"}], ["t1"]),
        )
        sink.submit(step)
        first = await sink.next_result()
        await sink.close()
        return [first]

    results = asyncio.run(scenario())
    assert lifecycle.errors == []
    result = results[0]
    assert result.outcome is StepOutcome.SUCCEEDED
    assert result.value == [{"node_id": "n1", "accepted": True, "text": "t1"}]
    assert result.usage is None
    assert sink.submitted == 1 and sink.settled == 1
    assert lifecycle.status == "DONE"
    assert lifecycle.workflow is not None
    spec = lifecycle.workflow["spec"]["stages"][0]["spec"]
    assert spec["network"] == "none"
    assert spec["entrypoint"] == "main"
    assert lifecycle.workflow["metadata"]["annotations"]["schedule_hint"][
        "selected_worker"
    ] == {"selected": {"row-python-llm_updated": "wkr-row"}}
    assert not (root / "bridge.sock").exists()
    assert root.is_dir()
    runtime = python_step.runtime_blob()
    object_name = f"tenant-one/{runtime.key}"
    assert spec["blobs"] == [
        {
            "url": f"http://lumid-data/blobs/{object_name}",
            "sha256": runtime.sha256,
            "headers": {"Authorization": "Bearer test-token"},
            "mountPath": python_step.TASK_RUNTIME_MOUNT,
        }
    ]
    assert lifecycle.blob_entry == spec["blobs"][0]
    assert sorted(_job_storage._blobs) == [object_name]
    assert runtime.object_name == runtime.key


def _entry_id(plan: RowRepeatPlan) -> str:
    return plan.steps[0].step_id


class _ScriptedGate:
    """A gate over a socket pair: the test's script plays the child."""

    def __init__(self, script: Any) -> None:
        self._script = script
        self._client: Any = None
        self._server: Any = None
        self._thread: threading.Thread | None = None
        self.staged = False
        self.closed = False

    def stage(self) -> str:
        import socket

        client, server = socket.socketpair()
        self._client = client
        self._server = server
        self.staged = True
        return "/mnt/ll-row/bridge.sock"

    def accept(self, challenge: str, timeout_s: float) -> Any:
        from lumilake_server.runtime.row_python_wire import (
            HelloFrame,
            encode_body,
            read_frame,
        )

        self._client.sendall(
            encode_body(HelloFrame(challenge=challenge, pid=1, uid=65534))
        )
        hello = read_frame(self._server.recv)
        assert isinstance(hello, HelloFrame)
        assert hello.challenge == challenge
        self._thread = threading.Thread(
            target=self._script, args=(self._server,), daemon=True
        )
        self._thread.start()
        return self._client

    def close(self) -> None:
        self.closed = True
        for sock in (self._client, self._server):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass


def test_the_sink_cap_is_read_from_the_plan(
    tmp_path: Path, _job_storage: _NamespacedStorage
) -> None:
    plan = _plan()
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )
    gate = _ScriptedGate(lambda server: None)
    lifecycle = _ChildLifecycle(tmp_path, _job_storage)
    sink = RowPythonSink(plan, placement, {"TopicStrings": ["t1"]}, lifecycle, gate)
    entry = _entry_id(plan)

    async def scenario() -> None:
        for i in range(plan.outstanding_cap):
            sink.submit(
                PythonStep(key=_key(i, entry), inputs=([{"node_id": f"n{i}"}], ["t1"]))
            )
        with pytest.raises(RowPythonRefusal, match="cap reached"):
            sink.submit(PythonStep(key=_key(999, entry), inputs=([], ["t1"])))

    asyncio.run(scenario())


def test_81_outstanding_python_steps_are_accepted(
    tmp_path: Path, _job_storage: _NamespacedStorage
) -> None:
    plan = _plan()
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )
    gate = _ScriptedGate(lambda server: None)
    lifecycle = _ChildLifecycle(tmp_path, _job_storage)
    sink = RowPythonSink(plan, placement, {"TopicStrings": ["t1"]}, lifecycle, gate)
    entry = _entry_id(plan)

    async def scenario() -> None:
        for i in range(81):
            sink.submit(
                PythonStep(key=_key(i, entry), inputs=([{"node_id": f"n{i}"}], ["t1"]))
            )
        assert sink.outstanding == 81

    asyncio.run(scenario())


def test_shared_budget_accepts_sixty_six_outstanding_python_steps(
    tmp_path: Path, _job_storage: _NamespacedStorage
) -> None:
    plan = _plan()
    assert plan.outstanding_cap == OUTSTANDING_CAP == MAX_OPEN_CHAT_CALLS
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )
    gate = _ScriptedGate(lambda server: None)
    lifecycle = _ChildLifecycle(tmp_path, _job_storage)
    sink = RowPythonSink(plan, placement, {"TopicStrings": ["t1"]}, lifecycle, gate)
    entry = _entry_id(plan)

    async def scenario() -> None:
        for i in range(66):
            sink.submit(
                PythonStep(key=_key(i, entry), inputs=([{"node_id": f"n{i}"}], ["t1"]))
            )
        assert sink.outstanding == 66
        for i in range(66, OUTSTANDING_CAP):
            sink.submit(
                PythonStep(key=_key(i, entry), inputs=([{"node_id": f"n{i}"}], ["t1"]))
            )
        with pytest.raises(RowPythonRefusal, match="cap reached"):
            sink.submit(PythonStep(key=_key(999, entry), inputs=([], ["t1"])))

    asyncio.run(scenario())


def test_a_queued_step_cancelled_before_dispatch_fails_without_running(
    tmp_path: Path,
    _job_storage: _NamespacedStorage,
) -> None:
    plan = _plan()
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )
    gate = _ScriptedGate(lambda server: None)
    lifecycle = _ChildLifecycle(tmp_path, _job_storage)
    sink = RowPythonSink(plan, placement, {"TopicStrings": ["t1"]}, lifecycle, gate)
    entry = _entry_id(plan)
    key = _key(0, entry)

    async def scenario() -> Any:
        sink.submit(PythonStep(key=key, inputs=([{"node_id": "n0"}], ["t1"])))
        sink.cancel(key)
        return await sink.next_result()

    result = asyncio.run(scenario())
    assert result.outcome is StepOutcome.FAILED
    assert result.error == "python step cancelled before dispatch"
    assert sink.ledger.get(key) == result


def test_a_step_with_the_wrong_slot_count_is_refused(
    tmp_path: Path, _job_storage: _NamespacedStorage
) -> None:
    plan = _plan()
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )
    gate = _ScriptedGate(lambda server: None)
    lifecycle = _ChildLifecycle(tmp_path, _job_storage)
    sink = RowPythonSink(plan, placement, {"TopicStrings": ["t1"]}, lifecycle, gate)
    entry = _entry_id(plan)

    async def scenario() -> None:
        with pytest.raises(Exception, match="declares 2 slots"):
            sink.submit(PythonStep(key=_key(0, entry), inputs=([{"node_id": "n0"}],)))

    asyncio.run(scenario())


def test_a_missing_invariant_is_refused_before_start(
    tmp_path: Path, _job_storage: _NamespacedStorage
) -> None:
    plan = _plan()
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )
    gate = _ScriptedGate(lambda server: None)
    lifecycle = _ChildLifecycle(tmp_path, _job_storage)
    with pytest.raises(Exception, match="has no staged values"):
        RowPythonSink(plan, placement, {}, lifecycle, gate)


def _read_frames(server: Any, count: int) -> list[Any]:
    from lumilake_server.runtime.row_python_wire import read_frame

    frames = []
    for _ in range(count):
        frame = read_frame(server.recv)
        if frame is None:
            break
        frames.append(frame)
    return frames


def test_a_protocol_fault_fails_outstanding_steps_and_close_raises(
    tmp_path: Path,
) -> None:
    from lumilake_server.runtime.row_python_wire import (
        InvokeFrame,
        ReadyFrame,
        ReplyFrame,
        encode_body,
    )

    plan = _plan()
    entry = _entry_id(plan)
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )

    def script(server: Any) -> None:
        ready = _read_frames(server, 1)
        assert isinstance(ready[0], ReadyFrame)
        invoke = _read_frames(server, 1)
        assert isinstance(invoke[0], InvokeFrame)
        # Wrong sequence number: the worker must fail closed.
        server.sendall(
            encode_body(ReplyFrame(seq=invoke[0].seq + 7, ok=True, output=[{"x": 1}]))
        )
        lifecycle.status = "DONE"
        server.close()

    gate = _ScriptedGate(script)
    lifecycle = _ScriptedLifecycle()
    sink = RowPythonSink(plan, placement, {"TopicStrings": ["t1"]}, lifecycle, gate)

    async def scenario() -> Any:
        key = _key(0, entry)
        sink.submit(PythonStep(key=key, inputs=([{"node_id": "n0"}], ["t1"])))
        result = await sink.next_result()
        with pytest.raises(RuntimeError, match="row python child failed"):
            await sink.close()
        return result

    result = asyncio.run(scenario())
    assert result.outcome is StepOutcome.UNKNOWN
    assert "reply for seq" in (result.error or "")


def test_a_failed_member_reply_names_repeat_position_attempt_and_member(
    tmp_path: Path,
) -> None:
    from lumilake_server.runtime.row_python_wire import (
        InvokeFrame,
        MemberStartFrame,
        ReadyFrame,
        ReplyFrame,
        encode_body,
    )

    plan = _plan()
    entry = _entry_id(plan)
    table = compile_row_python(plan)
    program = table.program_for(entry)
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )

    def script(server: Any) -> None:
        assert isinstance(_read_frames(server, 1)[0], ReadyFrame)
        invoke = _read_frames(server, 1)[0]
        assert isinstance(invoke, InvokeFrame)
        server.sendall(
            encode_body(
                MemberStartFrame(
                    seq=invoke.seq,
                    index=0,
                    step_id=program.members[0].step_id,
                )
            )
        )
        server.sendall(
            encode_body(
                ReplyFrame(
                    seq=invoke.seq,
                    ok=False,
                    failed_member=0,
                    error="ValueError: bad row",
                )
            )
        )
        from lumilake_server.runtime.row_python_wire import CloseFrame

        assert isinstance(_read_frames(server, 1)[0], CloseFrame)
        server.close()
        lifecycle.status = "DONE"

    gate = _ScriptedGate(script)
    lifecycle = _ScriptedLifecycle()
    sink = RowPythonSink(plan, placement, {"TopicStrings": ["t1"]}, lifecycle, gate)

    async def scenario() -> Any:
        sink.submit(
            PythonStep(key=_key(3, entry), inputs=([{"node_id": "n3"}], ["t1"]))
        )
        result = await sink.next_result()
        await sink.close()
        return result

    result = asyncio.run(scenario())
    assert result.outcome is StepOutcome.FAILED
    assert result.error == (
        "row repeat 'Updated' position 3 attempt 0 iteration 0 member"
        " 'ProfilePrompt': ValueError: bad row"
    )


def test_the_worker_watchdog_kills_a_child_that_never_replies(
    tmp_path: Path,
) -> None:
    import time

    from lumilake_server.runtime.row_python_wire import (
        InvokeFrame,
        MemberStartFrame,
        ReadyFrame,
        encode_body,
    )

    plan = _plan()
    entry = _entry_id(plan)
    table = compile_row_python(plan)
    program = table.program_for(entry)
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )

    def script(server: Any) -> None:
        assert isinstance(_read_frames(server, 1)[0], ReadyFrame)
        invoke = _read_frames(server, 1)[0]
        assert isinstance(invoke, InvokeFrame)
        server.sendall(
            encode_body(
                MemberStartFrame(
                    seq=invoke.seq,
                    index=0,
                    step_id=program.members[0].step_id,
                )
            )
        )
        time.sleep(5.0)

    gate = _ScriptedGate(script)
    lifecycle = _ScriptedLifecycle()
    sink = RowPythonSink(
        plan,
        placement,
        {"TopicStrings": ["t1"]},
        lifecycle,
        gate,
        member_slack_s=0.05,
    )
    # Shorten the member budget so the watchdog expires fast.
    member = program.members[0]
    program_short = program.model_copy(
        update={
            "members": (
                member.model_copy(update={"timeout_s": 0.05}),
                *program.members[1:],
            )
        }
    )
    sink._programs[program.program_id] = program_short

    async def scenario() -> Any:
        start = time.monotonic()
        sink.submit(
            PythonStep(key=_key(0, entry), inputs=([{"node_id": "n0"}], ["t1"]))
        )
        result = await sink.next_result()
        return result, time.monotonic() - start

    result, elapsed = asyncio.run(scenario())
    assert result.outcome is StepOutcome.UNKNOWN
    assert "watchdog expired" in (result.error or "")
    assert elapsed < 3.0


def test_the_watchdog_is_armed_on_send_for_member_one(tmp_path: Path) -> None:
    import time

    from lumilake_server.runtime.row_python_wire import (
        InvokeFrame,
        ReadyFrame,
    )

    plan = _plan()
    entry = _entry_id(plan)
    table = compile_row_python(plan)
    program = table.program_for(entry)
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )

    def script(server: Any) -> None:
        # The child takes the invoke and never starts member one.
        assert isinstance(_read_frames(server, 1)[0], ReadyFrame)
        invoke = _read_frames(server, 1)[0]
        assert isinstance(invoke, InvokeFrame)
        time.sleep(5.0)

    gate = _ScriptedGate(script)
    lifecycle = _ScriptedLifecycle()
    sink = RowPythonSink(
        plan,
        placement,
        {"TopicStrings": ["t1"]},
        lifecycle,
        gate,
        member_slack_s=0.05,
    )
    member = program.members[0]
    program_short = program.model_copy(
        update={
            "members": (
                member.model_copy(update={"timeout_s": 0.05}),
                *program.members[1:],
            )
        }
    )
    sink._programs[program.program_id] = program_short

    async def scenario() -> Any:
        start = time.monotonic()
        sink.submit(
            PythonStep(key=_key(0, entry), inputs=([{"node_id": "n0"}], ["t1"]))
        )
        result = await sink.next_result()
        return result, time.monotonic() - start

    result, elapsed = asyncio.run(scenario())
    assert result.outcome is StepOutcome.UNKNOWN
    assert "watchdog expired" in (result.error or "")
    assert elapsed < 3.0


class _FailingPublication(InMemoryJobStorage):
    """A store whose blob write fails."""

    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        raise OSError("archive unavailable")


def test_a_failed_runtime_blob_upload_submits_no_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_lumid_env(monkeypatch)
    monkeypatch.setattr(
        "lumilake_server.runtime.python_step.get_job_storage",
        lambda: _FailingPublication(),
    )
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    plan = _plan()
    entry = _entry_id(plan)
    placement = _placement(root)
    lifecycle = _ScriptedLifecycle()
    gate = _ScriptedGate(lambda server: None)
    sink = RowPythonSink(plan, placement, {"TopicStrings": ["t1"]}, lifecycle, gate)

    async def scenario() -> Any:
        sink.submit(
            PythonStep(key=_key(0, entry), inputs=([{"node_id": "n0"}], ["t1"]))
        )
        result = await sink.next_result()
        with pytest.raises(RuntimeError, match="row python child failed"):
            await sink.close()
        return result

    result = asyncio.run(scenario())
    assert result.outcome is StepOutcome.FAILED
    assert "archive unavailable" in (result.error or "")
    assert lifecycle.workflow is None
    assert not gate.staged


def test_two_prefixes_publish_the_same_digest_in_their_own_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_lumid_env(monkeypatch)
    runtime = python_step.runtime_blob()
    plan = _plan()
    entry = _entry_id(plan)
    stores = {
        "tenant-one": _NamespacedStorage("tenant-one"),
        "prefix-b/archive": _NamespacedStorage("prefix-b/archive"),
    }
    for index, (label, storage) in enumerate(stores.items()):
        monkeypatch.setattr(
            "lumilake_server.runtime.python_step.get_job_storage",
            lambda storage=storage: storage,
        )
        root = tmp_path / f"r{index}" / "c"
        root.parent.mkdir(parents=True)
        work = tmp_path / f"b{index}"
        work.mkdir()
        placement = _placement(root)
        lifecycle = _ChildLifecycle(work, storage)
        sink = RowPythonSink(
            plan, placement, {"TopicStrings": ["t1"]}, lifecycle, _gate(placement)
        )

        async def scenario() -> Any:
            sink.submit(
                PythonStep(key=_key(0, entry), inputs=([{"node_id": "n0"}], ["t1"]))
            )
            result = await sink.next_result()
            await sink.close()
            return result

        result = asyncio.run(scenario())
        assert result.outcome is StepOutcome.SUCCEEDED, result.error
        assert lifecycle.errors == []
        workflow = lifecycle.workflow
        assert workflow is not None
        spec = workflow["spec"]["stages"][0]["spec"]
        expected = f"http://lumid-data/blobs/{label}/{runtime.key}"
        assert spec["blobs"][0]["url"] == expected
        assert sorted(storage._blobs) == [f"{label}/{runtime.key}"]
    assert stores["tenant-one"]._blobs != stores["prefix-b/archive"]._blobs
    assert runtime.object_name == runtime.key


def test_close_with_an_unsettled_step_releases_the_ipc_lock_and_stops_the_child(
    tmp_path: Path,
    _job_storage: _NamespacedStorage,
) -> None:
    import socket
    import time

    from lumilake_server.runtime.row_python_helper import HostIpcHelper
    from lumilake_server.runtime.row_python_wire import (
        HelloFrame,
        InvokeFrame,
        ReadyFrame,
        encode_body,
        read_frame,
    )

    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    plan = _plan()
    placement = _placement(root)
    lifecycle = _ScriptedLifecycle()
    holder: dict[str, Any] = {}

    def child() -> None:
        deadline = time.monotonic() + 5.0
        path = root / "bridge.sock"
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(3)
        client.connect(str(path))
        challenge = holder["challenge"]
        client.sendall(
            encode_body(HelloFrame(challenge=challenge, pid=1, uid=os.getuid()))
        )
        assert isinstance(read_frame(client.recv), ReadyFrame)
        assert isinstance(read_frame(client.recv), InvokeFrame)
        holder["client"] = client
        holder["connected"].set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                if client.recv(1) == b"":
                    break
            except TimeoutError:
                continue
        lifecycle.status = "DONE"
        client.close()

    holder["connected"] = threading.Event()

    class _RecordingGate:
        def __init__(self) -> None:
            self._helper: HostIpcHelper | None = None

        def stage(self) -> str:
            helper = HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid())
            self._helper = helper
            helper.stage()
            helper.check_socket_permissions()
            holder["helper"] = helper
            return "/mnt/ll-row/bridge.sock"

        def accept(self, challenge: str, timeout_s: float) -> Any:
            holder["challenge"] = challenge
            thread = threading.Thread(target=child, daemon=True)
            thread.start()
            assert self._helper is not None
            return self._helper.accept_one(challenge, timeout_s=timeout_s)

        def close(self) -> None:
            if self._helper is not None:
                self._helper.close()

    sink = RowPythonSink(
        plan, placement, {"TopicStrings": ["t1"]}, lifecycle, _RecordingGate()
    )
    entry = _entry_id(plan)

    async def scenario() -> None:
        sink.submit(
            PythonStep(key=_key(0, entry), inputs=([{"node_id": "n0"}], ["t1"]))
        )
        await asyncio.to_thread(holder["connected"].wait, 5.0)
        assert holder["connected"].is_set()
        with pytest.raises(RuntimeError, match="unsettled"):
            await sink.close()
        holder["client"].close()

    asyncio.run(scenario())
    assert lifecycle.cancel_calls == []
    with HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid()) as helper:
        helper.stage()


def test_unsettled_close_waits_for_natural_exit_and_never_stops_a_python_task(
    tmp_path: Path,
) -> None:
    from lumilake_server.runtime.row_python_wire import InvokeFrame, ReadyFrame

    class _NoStopLifecycle(_ScriptedLifecycle):
        async def cancel_workflow(self, workflow_id: str) -> None:
            raise AssertionError("a child that exits on EOF must not be cancelled")

    plan = _plan()
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(tmp_path / "r" / "c"),
        ipc_container_root="/mnt/ll-row",
    )
    lifecycle = _NoStopLifecycle()
    attached = threading.Event()

    def script(server: Any) -> None:
        assert isinstance(_read_frames(server, 1)[0], ReadyFrame)
        assert isinstance(_read_frames(server, 1)[0], InvokeFrame)
        attached.set()
        try:
            data = server.recv(1)
        except OSError:
            data = b""
        assert data == b""
        lifecycle.status = "DONE"

    gate = _ScriptedGate(script)
    sink = RowPythonSink(plan, placement, {"TopicStrings": ["t1"]}, lifecycle, gate)
    entry = _entry_id(plan)

    async def scenario() -> None:
        sink.submit(
            PythonStep(key=_key(0, entry), inputs=([{"node_id": "n0"}], ["t1"]))
        )
        await asyncio.to_thread(attached.wait, 5.0)
        assert attached.is_set()
        with pytest.raises(RuntimeError, match="unsettled"):
            await sink.close()

    asyncio.run(scenario())
