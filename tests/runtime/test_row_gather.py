"""Gather driver: journaled submits/results around the row controller."""

import asyncio
import threading
import time
from typing import Any

import pytest
from pydantic import JsonValue

from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.row_gather import GatherDriver
from lumilake_server.runtime.row_journal import (
    RowJournal,
    RowJournalError,
    StepIssueRecord,
    StepResultRecord,
    parse_manifest,
    parse_segment,
)
from lumilake_server.runtime.row_repeat import RowRepeatController
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan, plan_from_repeat
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
    StepSink,
    StepUsage,
)
from lumilake_server.utils.job_storage import InMemoryJobStorage

_FUNCTIONS = {"decide": "def decide(items):\n    return items[0]"}


class _FakeSink:
    """Answers each submitted step immediately with a canned output row."""

    def __init__(self, reply_for: dict[int, list[Any]]) -> None:
        self.reply_for = reply_for
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: ChatStep | PythonStep) -> None:
        if not isinstance(step, PythonStep):
            raise AssertionError("only python steps run in the row body")
        self.submitted.append(step)
        key = step.key
        row = self.reply_for[key.position].pop(0)
        self._results.put_nowait(
            StepResult(
                key=key,
                outcome=StepOutcome.SUCCEEDED,
                value=[row],
                usage=StepUsage(prompt_tokens=1, completion_tokens=2),
                error=None,
            )
        )

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        return None


def _plan() -> RowRepeatPlan:
    document = {
        "name": "t",
        "inputs": {"Touched": [], "Topics": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 16,
                "attempt_seconds": [40, 80],
                "output": "Decide",
                "body": [
                    {
                        "id": "Decide",
                        "op": "LambdaOp",
                        "inputs": ["$in", "Topics"],
                        "mode": "list",
                        "fn_name": "decide",
                        "uses": ["decide"],
                    }
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }
    workflow = read_workflow(document)
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    return plan_from_repeat(
        repeat,
        plan_id="p1",
        input_id="input_node",
        gather_id="gather_node",
        invariant_nodes={"Topics": "inv_node"},
    )


@pytest.mark.asyncio
async def test_gather_driver_journals_issues_and_results_and_orders_rows() -> None:
    plan = _plan()
    rows: list[JsonValue] = [
        {"node_id": "a", "accepted": False},
        {"node_id": "b", "accepted": True},
    ]
    replies = {
        0: [
            {"node_id": "a", "accepted": False},
            {"node_id": "a", "accepted": True},
        ],
        1: [{"node_id": "b", "accepted": True}],
    }
    sink = _FakeSink(replies)
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-1")
    journal.start()
    outcome = await GatherDriver(sink, journal).run(plan, rows, {"Topics": ["t1"]})
    await journal.close()
    assert outcome.rows == [
        {"node_id": "a", "accepted": True},
        {"node_id": "b", "accepted": True},
    ]
    assert outcome.usage == StepUsage(prompt_tokens=3, completion_tokens=6)
    assert outcome.issued_steps == 3
    assert outcome.settled_steps == 3
    manifest_body, _ = storage._blobs[journal.manifest_key]
    manifest = parse_manifest(manifest_body)
    records = []
    for segment in manifest.segments:
        body, _ = storage._blobs[segment]
        records.extend(parse_segment(body))
    issues = [r for r in records if isinstance(r, StepIssueRecord)]
    results = [r for r in records if isinstance(r, StepResultRecord)]
    assert len(issues) == 3
    assert len(results) == 3
    assert all(r.side.value == "python" for r in issues)
    assert [r.key.position for r in issues] == [0, 1, 0]
    assert [r.key.position for r in results] == [0, 1, 0]
    assert results[0].reply == [{"node_id": "a", "accepted": False}]
    assert results[2].reply == [{"node_id": "a", "accepted": True}]
    assert results[0].usage == StepUsage(prompt_tokens=1, completion_tokens=2)


def _records(storage: InMemoryJobStorage, journal: RowJournal) -> list[Any]:
    if journal.manifest_key not in storage._blobs:
        return []
    manifest_body, _ = storage._blobs[journal.manifest_key]
    manifest = parse_manifest(manifest_body)
    records: list[Any] = []
    for segment in manifest.segments:
        body, _ = storage._blobs[segment]
        records.extend(parse_segment(body))
    return records


@pytest.mark.asyncio
async def test_gather_driver_empty_input_issues_nothing() -> None:
    plan = _plan()
    sink = _FakeSink({})
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-empty")
    journal.start()
    outcome = await GatherDriver(sink, journal).run(plan, [], {"Topics": []})
    await journal.close()
    assert outcome.rows == []
    assert outcome.issued_steps == 0
    assert outcome.settled_steps == 0
    assert outcome.usage == StepUsage(prompt_tokens=0, completion_tokens=0)
    assert sink.submitted == []
    assert _records(storage, journal) == []


class _BlockingStorage(InMemoryJobStorage):
    """Blocks the first segment commit so a send cannot happen before it."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.blocked = False

    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        if key.endswith(".jsonl") and not self.blocked:
            self.blocked = True
            self.entered.set()
            self.gate.wait(timeout=10)
        return super().save_blob(key, data, content_type)


@pytest.mark.asyncio
async def test_gather_driver_commits_a_chat_issue_before_sending() -> None:
    plan = _chat_plan()
    sink = _EchoSink()
    storage = _BlockingStorage()
    journal = RowJournal(storage, "job-1", "exec-gate")
    journal.start()
    task = asyncio.create_task(
        GatherDriver(sink, journal).run(plan, [{"node_id": "a", "text": "hi"}], {})
    )
    await asyncio.to_thread(storage.entered.wait, 5)
    await asyncio.sleep(0.05)
    assert sink.submitted == []
    storage.gate.set()
    outcome = await task
    await journal.close()
    assert len(sink.submitted) >= 2
    assert outcome.rows == [
        {"node_id": "a", "text": "hi", "reply": "ok", "accepted": True}
    ]


class _ExpiringSink:
    """Never answers the first attempt; answers the retry after expiry."""

    def __init__(self) -> None:
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()
        self._first_key: StepKey | None = None

    def submit(self, step: ChatStep | PythonStep) -> None:
        if not isinstance(step, PythonStep):
            raise AssertionError("only python steps run in the row body")
        self.submitted.append(step)
        if self._first_key is None:
            self._first_key = step.key
            return
        self._results.put_nowait(
            StepResult(
                key=self._first_key,
                outcome=StepOutcome.SUCCEEDED,
                value=[{"node_id": "a", "accepted": False}],
                usage=StepUsage(prompt_tokens=4, completion_tokens=5),
                error=None,
            )
        )
        self._results.put_nowait(
            StepResult(
                key=step.key,
                outcome=StepOutcome.SUCCEEDED,
                value=[{"node_id": "a", "accepted": True}],
                usage=StepUsage(prompt_tokens=1, completion_tokens=1),
                error=None,
            )
        )

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_gather_driver_retries_after_deadline_expiry(monkeypatch: Any) -> None:
    plan = _plan().model_copy(update={"attempt_seconds": (0.01, 0.01)})
    sink = _ExpiringSink()
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-exp", now=lambda: 10.0)
    journal.start()
    outcome = await GatherDriver(sink, journal).run(
        plan, [{"node_id": "a"}], {"Topics": ["t1"]}
    )
    await journal.close()
    assert len(sink.submitted) == 2
    assert sink.submitted[0].key.attempt == 0
    assert sink.submitted[1].key.attempt == 1
    assert outcome.rows == [{"node_id": "a", "accepted": True}]
    assert outcome.usage == StepUsage(prompt_tokens=5, completion_tokens=6)


class _FailingSink:
    def __init__(self) -> None:
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: ChatStep | PythonStep) -> None:
        if not isinstance(step, PythonStep):
            raise AssertionError("only python steps run in the row body")
        self.submitted.append(step)
        self._results.put_nowait(
            StepResult(
                key=step.key,
                outcome=StepOutcome.FAILED,
                value=[],
                usage=None,
                error="boom",
            )
        )

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_gather_driver_failure_settles_outstanding_and_journals() -> None:
    plan = _plan()
    sink = _FailingSink()
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-fail")
    journal.start()
    with pytest.raises(Exception, match="failed"):
        await GatherDriver(sink, journal).run(
            plan,
            [{"node_id": "a"}, {"node_id": "b"}],
            {"Topics": ["t1"]},
        )
    await journal.close()
    records = _records(storage, journal)
    results = [r for r in records if isinstance(r, StepResultRecord)]
    assert len(results) == 2
    assert all(r.outcome is StepOutcome.FAILED for r in results)
    assert all(r.error == "boom" for r in results)


class _NeverAnsweringSink:
    def __init__(self) -> None:
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: ChatStep | PythonStep) -> None:
        if not isinstance(step, PythonStep):
            raise AssertionError("only python steps run in the row body")
        self.submitted.append(step)

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)
        self._results.put_nowait(
            StepResult(
                key=key,
                outcome=StepOutcome.UNKNOWN,
                value=[],
                usage=StepUsage(prompt_tokens=2, completion_tokens=3),
                error="cancelled while in flight",
            )
        )

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_gather_driver_cancel_settles_late_call_unknown() -> None:
    plan = _plan().model_copy(update={"attempt_seconds": (0.01, 0.01)})
    sink = _NeverAnsweringSink()
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-cancel")
    journal.start()
    task = asyncio.create_task(
        GatherDriver(sink, journal, job_deadline=time.monotonic() + 0.05).run(
            plan, [{"node_id": "a"}], {"Topics": ["t1"]}
        )
    )
    with pytest.raises(Exception, match="deadline"):
        await task
    await journal.close()
    records = _records(storage, journal)
    results = [r for r in records if isinstance(r, StepResultRecord)]
    assert len(results) == len(sink.submitted)
    assert all(r.outcome is StepOutcome.UNKNOWN for r in results)
    assert all(
        r.usage == StepUsage(prompt_tokens=2, completion_tokens=3) for r in results
    )


class _VirtualClock:
    def __init__(self, start: float) -> None:
        self.value = start

    def now(self) -> float:
        return self.value


@pytest.mark.asyncio
async def test_gather_driver_cancel_parked_in_wait_settles_once() -> None:
    plan = _plan()
    sink = _NeverAnsweringSink()
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-parked-cancel")
    journal.start()
    task = asyncio.create_task(
        GatherDriver(sink, journal).run(plan, [{"node_id": "a"}], {"Topics": ["t1"]})
    )
    for _ in range(100):
        if sink.submitted:
            break
        await asyncio.sleep(0.01)
    assert len(sink.submitted) == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)
    await journal.close()
    assert sink.cancelled == [sink.submitted[0].key]
    results = [r for r in _records(storage, journal) if isinstance(r, StepResultRecord)]
    assert len(results) == 1
    assert results[0].outcome is StepOutcome.UNKNOWN
    current = asyncio.all_tasks()
    for leftover in current:
        if leftover is not asyncio.current_task():
            assert "next_result" not in repr(leftover) or leftover.done()


@pytest.mark.asyncio
async def test_gather_driver_reply_at_poll_timeout_is_not_lost() -> None:
    plan = _plan().model_copy(update={"attempt_seconds": (0.02, 0.02)})
    clock = _VirtualClock(0.0)
    sink = _NeverAnsweringSink()
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-poll-boundary")
    journal.start()
    task = asyncio.create_task(
        GatherDriver(sink, journal, clock=clock).run(
            plan, [{"node_id": "a"}], {"Topics": ["t1"]}
        )
    )
    for _ in range(100):
        if sink.submitted:
            break
        await asyncio.sleep(0.005)
    clock.value = 0.02
    await asyncio.sleep(0.0)
    key = sink.submitted[0].key
    sink._results.put_nowait(
        StepResult(
            key=key,
            outcome=StepOutcome.SUCCEEDED,
            value=[{"node_id": "a", "accepted": True}],
            usage=StepUsage(prompt_tokens=1, completion_tokens=1),
            error=None,
        )
    )
    outcome = await asyncio.wait_for(task, timeout=2.0)
    await journal.close()
    assert outcome.rows == [{"node_id": "a", "accepted": True}]
    results = [r for r in _records(storage, journal) if isinstance(r, StepResultRecord)]
    assert len(results) == 1


@pytest.mark.asyncio
async def test_gather_driver_journal_failure_fails_closed() -> None:
    plan = _plan()
    sink = _FakeSink({0: [{"node_id": "a", "accepted": True}]})

    class _NoStorage(InMemoryJobStorage):
        def save_blob(self, key: str, data: bytes, content_type: str) -> str:
            raise OSError("blob store down")

    journal = RowJournal(_NoStorage(), "job-1", "exec-no-store")
    journal.start()
    with pytest.raises(RowJournalError):
        await GatherDriver(sink, journal).run(
            plan, [{"node_id": "a"}], {"Topics": ["t1"]}
        )
    assert journal.committed_records == 0


class _FailingResultStorage(InMemoryJobStorage):
    """Fails the blob write that carries the first StepResultRecord."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.failed = False

    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        if not self.failed and b'"step_result"' in data:
            self.failed = True
            if self.mode == "append":
                raise OSError("result segment append failed")
            self._blobs[key] = (data, content_type)
            raise TimeoutError("result commit acknowledgement lost")
        return super().save_blob(key, data, content_type)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["append", "commit"])
async def test_gather_driver_result_storage_failure_fails_without_waiting(
    mode: str,
) -> None:
    plan = _plan()
    sink = _FakeSink({0: [{"node_id": "a", "accepted": True}]})
    storage = _FailingResultStorage(mode)
    journal = RowJournal(storage, "job-1", f"exec-result-{mode}")
    journal.start()
    with pytest.raises(RowJournalError):
        await asyncio.wait_for(
            GatherDriver(sink, journal).run(
                plan, [{"node_id": "a"}], {"Topics": ["t1"]}
            ),
            timeout=2.0,
        )
    assert len(sink.submitted) == 1
    assert journal.committed_records == 1
    with pytest.raises(RowJournalError):
        await journal.close()


@pytest.mark.asyncio
async def test_gather_driver_routing_error_keeps_other_result_journaled_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan()
    rows: list[JsonValue] = [{"node_id": "a"}, {"node_id": "b"}]
    replies = {
        0: [{"node_id": "a", "accepted": False}, {"node_id": "a", "accepted": True}],
        1: [{"node_id": "b", "accepted": False}, {"node_id": "b", "accepted": True}],
    }
    sink = _FakeSink(replies)
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-route-raise")
    journal.start()
    original = RowRepeatController.on_result
    raised = {"done": False}

    def raising(self: RowRepeatController, result: StepResult) -> list[int]:
        if not raised["done"]:
            raised["done"] = True
            raise RuntimeError("routing raised")
        return original(self, result)

    monkeypatch.setattr(RowRepeatController, "on_result", raising)
    with pytest.raises(RuntimeError, match="routing raised"):
        await asyncio.wait_for(
            GatherDriver(sink, journal).run(plan, rows, {"Topics": ["t1"]}),
            timeout=2.0,
        )
    await journal.close()
    assert len(sink.submitted) == 2
    results = [r for r in _records(storage, journal) if isinstance(r, StepResultRecord)]
    assert len(results) == 2
    assert len({r.key for r in results}) == 2
    commits = [
        r for r in _records(storage, journal) if type(r).__name__ == "RowCommitRecord"
    ]
    assert commits == []


class _RaisingReaderSink:
    """Answers the first key once, then raises with the second key still open."""

    def __init__(self) -> None:
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()
        self._reads = 0

    def submit(self, step: ChatStep | PythonStep) -> None:
        if not isinstance(step, PythonStep):
            raise AssertionError("only python steps run in the row body")
        self.submitted.append(step)
        if step.key.position == 0:
            self._results.put_nowait(
                StepResult(
                    key=step.key,
                    outcome=StepOutcome.SUCCEEDED,
                    value=[{"node_id": "a", "accepted": True}],
                    usage=StepUsage(prompt_tokens=1, completion_tokens=2),
                    error=None,
                )
            )

    async def next_result(self) -> StepResult:
        self._reads += 1
        if self._reads > 1:
            raise OSError("side reader died")
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_gather_driver_dead_reader_fails_closed_without_hanging() -> None:
    plan = _plan()
    rows: list[JsonValue] = [{"node_id": "a"}, {"node_id": "b"}]
    sink = _RaisingReaderSink()
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-dead-reader")
    journal.start()
    with pytest.raises(OSError, match="side reader died"):
        await asyncio.wait_for(
            GatherDriver(sink, journal).run(plan, rows, {"Topics": ["t1"]}),
            timeout=2.0,
        )
    await journal.close()
    assert len(sink.submitted) == 2
    results = [r for r in _records(storage, journal) if isinstance(r, StepResultRecord)]
    assert len(results) == 2
    assert sorted(r.outcome.value for r in results) == ["succeeded", "unknown"]


@pytest.mark.asyncio
async def test_gather_driver_reader_exit_with_debt_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan()
    rows: list[JsonValue] = [{"node_id": "a"}, {"node_id": "b"}]
    sink = _FakeSink(
        {
            0: [{"node_id": "a", "accepted": True}],
            1: [{"node_id": "b", "accepted": True}],
        }
    )
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-reader-exit")
    journal.start()

    async def exiting(sink: StepSink, receipts: Any) -> None:
        return None

    monkeypatch.setattr("lumilake_server.runtime.row_gather._pump_results", exiting)
    with pytest.raises(Exception, match="reader exited"):
        await asyncio.wait_for(
            GatherDriver(sink, journal).run(plan, rows, {"Topics": ["t1"]}),
            timeout=2.0,
        )
    await journal.close()
    assert len(sink.submitted) == 2


@pytest.mark.asyncio
async def test_gather_driver_cancel_drain_with_result_storage_failure_returns() -> None:
    plan = _plan()
    sink = _NeverAnsweringSink()
    storage = _FailingResultStorage("append")
    journal = RowJournal(storage, "job-1", "exec-spin-probe")
    journal.start()
    task = asyncio.create_task(
        GatherDriver(sink, journal).run(plan, [{"node_id": "a"}], {"Topics": ["t1"]})
    )
    for _ in range(100):
        if sink.submitted:
            break
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)
    assert sink.cancelled == [sink.submitted[0].key]
    results = [r for r in _records(storage, journal) if isinstance(r, StepResultRecord)]
    assert results == []


class _RejectingSubmitSink:
    """Accepts one step, rejects the second, and keeps its reader live."""

    def __init__(self) -> None:
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: ChatStep | PythonStep) -> None:
        if not isinstance(step, PythonStep):
            raise AssertionError("only python steps run in the row body")
        if self.submitted:
            raise RuntimeError("refused the next submit")
        self.submitted.append(step)

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)
        self._results.put_nowait(
            StepResult(
                key=key,
                outcome=StepOutcome.UNKNOWN,
                value=[],
                usage=None,
                error="cancelled before reply",
            )
        )

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_gather_driver_rejected_submit_faults_without_hanging() -> None:
    plan = _plan()
    rows: list[JsonValue] = [{"node_id": "a"}, {"node_id": "b"}]
    sink = _RejectingSubmitSink()
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-reject")
    journal.start()
    with pytest.raises(Exception, match="submit refused"):
        await asyncio.wait_for(
            GatherDriver(sink, journal).run(plan, rows, {"Topics": ["t1"]}),
            timeout=2.0,
        )
    await journal.close()
    assert len(sink.submitted) == 1


def _chat_plan() -> RowRepeatPlan:
    document = {
        "name": "rows",
        "inputs": {"Rows": []},
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 4,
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
                            {"label": "p", "node": "$in", "path": "items.output.text"}
                        ],
                        "config": {"model": "m"},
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
    workflow = read_workflow(document)
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    return plan_from_repeat(
        repeat,
        plan_id="p-chat",
        input_id="input_node",
        gather_id="gather_node",
        invariant_nodes={},
    )


class _SlowStore(InMemoryJobStorage):
    """Blocks the first segment write until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.entered = threading.Event()

    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        if key.endswith(".jsonl") and not self.gate.is_set():
            self.entered.set()
            self.gate.wait(timeout=10)
        return super().save_blob(key, data, content_type)


class _EchoSink:
    """Answers Python and chat steps immediately."""

    def __init__(self) -> None:
        self.submitted: list[ChatStep | PythonStep] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: ChatStep | PythonStep) -> None:
        self.submitted.append(step)
        if isinstance(step, ChatStep):
            value: list[Any] = ["ok"]
        elif step.key.repeat_id == "p-chat":
            value = [{"node_id": "a", "text": "hi", "reply": "ok", "accepted": True}]
        else:
            value = [{"node_id": "a", "accepted": True}]
        self._results.put_nowait(
            StepResult(
                key=step.key,
                outcome=StepOutcome.SUCCEEDED,
                value=value,
                usage=StepUsage(prompt_tokens=1, completion_tokens=2),
                error=None,
            )
        )

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        return None

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_python_step_runs_without_waiting_for_its_journal_group() -> None:
    plan = _plan()
    sink = _EchoSink()
    storage = _SlowStore()
    journal = RowJournal(storage, "job-1", "exec-fast-python")
    journal.start()
    task = asyncio.create_task(
        GatherDriver(sink, journal).run(
            plan, [{"node_id": "a", "accepted": True}], {"Topics": ["t1"]}
        )
    )
    await asyncio.to_thread(storage.entered.wait, 5)
    for _ in range(100):
        if sink.submitted:
            break
        await asyncio.sleep(0.01)
    assert sink.submitted != [], "the python step waited for its journal group"
    assert not task.done()
    storage.gate.set()
    outcome = await asyncio.wait_for(task, timeout=5.0)
    await journal.close()
    assert outcome.rows == [{"node_id": "a", "accepted": True}]
    results = [r for r in _records(storage, journal) if isinstance(r, StepResultRecord)]
    assert len(results) == 1


@pytest.mark.asyncio
async def test_chat_step_is_not_sent_before_its_issue_is_stored() -> None:
    plan = _chat_plan()
    sink = _EchoSink()
    storage = _SlowStore()
    journal = RowJournal(storage, "job-1", "exec-slow-chat")
    journal.start()
    task = asyncio.create_task(
        GatherDriver(sink, journal).run(plan, [{"node_id": "a", "text": "hi"}], {})
    )
    await asyncio.to_thread(storage.entered.wait, 5)
    await asyncio.sleep(0.05)
    chats = [step for step in sink.submitted if isinstance(step, ChatStep)]
    assert chats == [], "the chat step was sent before its issue was stored"
    storage.gate.set()
    outcome = await asyncio.wait_for(task, timeout=5.0)
    await journal.close()
    assert len(sink.submitted) >= 2
    assert isinstance(sink.submitted[0], ChatStep)
    assert outcome.rows == [
        {"node_id": "a", "text": "hi", "reply": "ok", "accepted": True}
    ]
    issues = [r for r in _records(storage, journal) if isinstance(r, StepIssueRecord)]
    results = [r for r in _records(storage, journal) if isinstance(r, StepResultRecord)]
    assert len(issues) == 2 and len(results) == 2


@pytest.mark.asyncio
async def test_python_step_journal_failure_still_fails_the_job() -> None:
    plan = _plan()

    class _DeadStore(InMemoryJobStorage):
        def save_blob(self, key: str, data: bytes, content_type: str) -> str:
            raise OSError("blob store down")

    sink = _EchoSink()
    journal = RowJournal(_DeadStore(), "job-1", "exec-dead-python")
    journal.start()
    with pytest.raises(RowJournalError):
        await asyncio.wait_for(
            GatherDriver(sink, journal).run(
                plan, [{"node_id": "a", "accepted": True}], {"Topics": ["t1"]}
            ),
            timeout=5.0,
        )
