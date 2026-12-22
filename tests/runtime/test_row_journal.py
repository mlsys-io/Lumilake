"""Row journal: group commits into segments, manifest, backpressure and failure."""

import asyncio
import threading

import pytest

from lumilake_server.runtime.row_journal import (
    JournalService,
    RowJournal,
    RowJournalError,
    RowJournalManifest,
    ServiceIssueRecord,
    ServiceStartedRecord,
    StepResultRecord,
    input_digests,
    parse_manifest,
    parse_segment,
    prompt_digest,
    step_issue_record,
    step_result_record,
)
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepMessage,
    StepOutcome,
    StepResult,
    StepUsage,
)
from lumilake_server.utils.job_storage import InMemoryJobStorage


def _key(step_id: str = "s1") -> StepKey:
    return StepKey(
        generation=0,
        repeat_id="repeat-1",
        position=0,
        attempt=0,
        iteration=0,
        step_id=step_id,
        occurrence=0,
    )


def _chat_step() -> ChatStep:
    return ChatStep(
        key=_key("chat"),
        messages=(StepMessage(role="user", content="hello"),),
        seed=None,
    )


class _FailingStorage(InMemoryJobStorage):
    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        raise OSError("blob store down")


class _GatedStorage(InMemoryJobStorage):
    """Blocks the first save until the gate opens, then saves everything."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.blocked_once = False

    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        if not self.blocked_once:
            self.blocked_once = True
            self.entered.set()
            self.gate.wait(timeout=10)
        return super().save_blob(key, data, content_type)


@pytest.mark.asyncio
async def test_journal_groups_records_into_segments_and_lists_manifest() -> None:
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-1")
    journal.start()
    issue = step_issue_record(_chat_step(), now=1.0)
    result = step_result_record(
        StepResult(
            key=_key("chat"),
            outcome=StepOutcome.SUCCEEDED,
            value=["reply"],
            usage=StepUsage(prompt_tokens=3, completion_tokens=2),
            error=None,
        ),
        elapsed_s=0.25,
        now=2.0,
    )
    journal.append_nowait(
        ServiceIssueRecord(
            service=JournalService.SERVE,
            plan_id="p1",
            submit_id="sub-1",
            worker_id="gpu-1",
            recorded_at=0.5,
        )
    )
    journal.append_nowait(
        ServiceStartedRecord(
            service=JournalService.SERVE,
            plan_id="p1",
            submit_id="sub-1",
            workflow_id="wf-1",
            task_id="tsk-1",
            recorded_at=0.6,
        )
    )
    journal.append_nowait(issue)
    journal.append_nowait(result)
    await journal.flush()
    manifest_body, _ = storage._blobs[journal.manifest_key]
    manifest = parse_manifest(manifest_body)
    assert isinstance(manifest, RowJournalManifest)
    assert manifest.execution_id == "exec-1"
    assert manifest.job_id == "job-1"
    assert len(manifest.segments) == 1
    assert len(manifest.services) == 1
    service = manifest.services[0]
    assert service.service is JournalService.SERVE
    assert service.submit_id == "sub-1"
    assert service.workflow_id == "wf-1"
    assert service.task_id == "tsk-1"
    body, _ = storage._blobs[manifest.segments[0]]
    records = parse_segment(body)
    assert [type(record).__name__ for record in records] == [
        "ServiceIssueRecord",
        "ServiceStartedRecord",
        "StepIssueRecord",
        "StepResultRecord",
    ]
    final = records[-1]
    assert isinstance(final, StepResultRecord)
    assert final.reply == ["reply"]
    assert final.usage == StepUsage(prompt_tokens=3, completion_tokens=2)
    assert final.reply_digest
    await journal.close()
    assert journal.committed_records == 4


def test_journal_issue_records_digest_prompt_and_inputs() -> None:
    chat = step_issue_record(_chat_step(), now=1.0)
    assert chat.side.value == "chat"
    assert chat.prompt_digest == prompt_digest(_chat_step().messages)
    python = PythonStep(key=_key("py"), inputs=([1, 2], ["a"]))
    py_issue = step_issue_record(python, now=1.0)
    assert py_issue.side.value == "python"
    assert py_issue.input_digests == input_digests(python.inputs)
    assert len(py_issue.input_digests) == 2
    assert py_issue.input_digests[0] != py_issue.input_digests[1]


@pytest.mark.asyncio
async def test_journal_backpressures_while_pending_is_full() -> None:
    storage = _GatedStorage()
    journal = RowJournal(storage, "job-1", "exec-1", max_pending=1)
    journal.start()
    journal.append_nowait(
        ServiceIssueRecord(
            service=JournalService.PYTHON,
            plan_id="p1",
            submit_id="sub-1",
            worker_id="cpu-1",
            recorded_at=0.1,
        )
    )
    await asyncio.to_thread(storage.entered.wait, 5)
    journal.append_nowait(
        ServiceIssueRecord(
            service=JournalService.PYTHON,
            plan_id="p1",
            submit_id="sub-2",
            worker_id="cpu-1",
            recorded_at=0.2,
        )
    )
    with pytest.raises(RowJournalError, match="backpressured"):
        journal.append_nowait(
            ServiceIssueRecord(
                service=JournalService.PYTHON,
                plan_id="p1",
                submit_id="sub-3",
                worker_id="cpu-1",
                recorded_at=0.3,
            )
        )
    append_task = asyncio.create_task(
        journal.append(
            ServiceIssueRecord(
                service=JournalService.PYTHON,
                plan_id="p1",
                submit_id="sub-3",
                worker_id="cpu-1",
                recorded_at=0.3,
            )
        )
    )
    await asyncio.sleep(0)
    assert not append_task.done()
    storage.gate.set()
    await journal.flush()
    await append_task
    await journal.flush()
    assert journal.committed_records == 3
    await journal.close()


@pytest.mark.asyncio
async def test_journal_write_failure_fails_closed() -> None:
    journal = RowJournal(_FailingStorage(), "job-1", "exec-1")
    journal.start()
    journal.append_nowait(
        ServiceIssueRecord(
            service=JournalService.SERVE,
            plan_id="p1",
            submit_id="sub-1",
            worker_id="gpu-1",
            recorded_at=0.1,
        )
    )
    with pytest.raises(RowJournalError, match="row journal write failed"):
        await journal.flush()
    with pytest.raises(RowJournalError, match="row journal write failed"):
        await journal.close()


@pytest.mark.asyncio
async def test_journal_segment_rotation_with_small_segment_limit() -> None:
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-1", segment_max_bytes=1)
    journal.start()
    for n in range(3):
        journal.append_nowait(
            ServiceIssueRecord(
                service=JournalService.PYTHON,
                plan_id="p1",
                submit_id=f"sub-{n}",
                worker_id="cpu-1",
                recorded_at=float(n),
            )
        )
    await journal.flush()
    await journal.close()
    manifest_body, _ = storage._blobs[journal.manifest_key]
    manifest = parse_manifest(manifest_body)
    assert len(manifest.segments) >= 2
    total = 0
    for segment in manifest.segments:
        body, _ = storage._blobs[segment]
        total += len(parse_segment(body))
    assert total == 3


class _FailingAfterFirstStorage(InMemoryJobStorage):
    """Blocks the first blob save, then fails every later save."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.saves = 0

    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        self.saves += 1
        if self.saves == 1:
            self.entered.set()
            self.gate.wait(timeout=10)
            return super().save_blob(key, data, content_type)
        raise OSError("blob store down")


@pytest.mark.asyncio
async def test_journal_writer_failure_wakes_blocked_append_and_barrier() -> None:
    storage = _FailingAfterFirstStorage()
    journal = RowJournal(storage, "job-1", "exec-blocked", max_pending=1)
    journal.start()
    journal.append_nowait(
        ServiceIssueRecord(
            service=JournalService.PYTHON,
            plan_id="p1",
            submit_id="sub-1",
            worker_id="cpu-1",
            recorded_at=0.1,
        )
    )
    await asyncio.to_thread(storage.entered.wait, 5)
    journal.append_nowait(
        ServiceIssueRecord(
            service=JournalService.PYTHON,
            plan_id="p1",
            submit_id="sub-2",
            worker_id="cpu-1",
            recorded_at=0.2,
        )
    )
    append_task = asyncio.create_task(
        journal.append(
            ServiceIssueRecord(
                service=JournalService.PYTHON,
                plan_id="p1",
                submit_id="sub-3",
                worker_id="cpu-1",
                recorded_at=0.3,
            )
        )
    )
    barrier_task = asyncio.create_task(journal.wait_committed(journal.barrier()))
    await asyncio.sleep(0)
    assert not append_task.done()
    storage.gate.set()
    with pytest.raises(RowJournalError):
        await asyncio.wait_for(append_task, timeout=2.0)
    with pytest.raises(RowJournalError):
        await asyncio.wait_for(barrier_task, timeout=2.0)
