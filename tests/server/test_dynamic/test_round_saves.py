"""A dynamic job's saves all go through one per-job writer, in order."""

import asyncio
import threading
from collections.abc import Iterator

import pytest

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.records import JobRecord, JobStatus
from lumilake_server.routes import jobs as job_routes
from lumilake_server.schemas.io import LocationType, S3Location
from lumilake_server.utils.job_storage import InMemoryJobStorage


def _record(job_id: str, status: JobStatus = JobStatus.RUNNING) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        status=status,
        submitted_at="2026-01-01T00:00:00+00:00",
        inputs={},
        output_location={"g": S3Location(type=LocationType.S3, prefix="out/")},
    )


class _RecordingStorage(InMemoryJobStorage):
    def __init__(self) -> None:
        super().__init__()
        self.written: list[tuple[str, JobStatus]] = []
        self.blocked = False
        self.release = threading.Event()
        self.entered = threading.Event()
        self.calls = 0

    def _save_locked(self, record: JobRecord) -> None:
        self.calls += 1
        if self.blocked:
            self.entered.set()
            self.release.wait(timeout=5)
        super()._save_locked(record)
        self.written.append((record.job_id, record.status))


async def _wait_entered(storage: _RecordingStorage) -> bool:
    for _ in range(500):
        if storage.entered.is_set():
            return True
        await asyncio.sleep(0.01)
    return False


@pytest.fixture
def storage() -> Iterator[_RecordingStorage]:
    storage = _RecordingStorage()
    job_storage_module._job_storage = storage
    job_routes._job_storage = storage
    job_routes._save_writers.clear()
    yield storage
    job_routes._save_writers.clear()


@pytest.mark.anyio
async def test_a_replaced_snapshot_is_not_written(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    running = _record("j")
    await job_routes._save_job_record(running, wait=False)
    assert await _wait_entered(storage)
    # Two snapshots queued behind the save in flight: the second replaces the
    # first, so only the newest lands.
    await job_routes._save_job_record(_record("j", JobStatus.RUNNING), wait=False)
    completed = _record("j", JobStatus.COMPLETED)
    await job_routes._save_job_record(completed, wait=False)
    storage.release.set()
    await job_routes._settle_job_saves("j")
    assert storage.written == [("j", JobStatus.RUNNING), ("j", JobStatus.COMPLETED)]
    # The job's writer is dropped when the job ends.
    await job_routes._close_job_saves("j")
    assert "j" not in job_routes._save_writers


@pytest.mark.anyio
async def test_failed_save_raises_at_the_next_save_and_later_saves_stop(
    storage: _RecordingStorage,
) -> None:
    real_save = storage.save
    calls = {"n": 0}

    def fail_first(record: JobRecord) -> None:
        calls["n"] += 1
        raise RuntimeError("archive unavailable")

    storage.save = fail_first  # type: ignore[method-assign]
    await job_routes._save_job_record(_record("j"), wait=False)
    with pytest.raises(RuntimeError, match="archive unavailable"):
        await job_routes._save_job_record(_record("j", JobStatus.FAILED))
    # No later snapshot was saved after the failure.
    assert storage.written == []
    storage.save = real_save  # type: ignore[method-assign]
    # The job's failure handler can still write its FAILED record.
    await job_routes._save_job_record(_record("j", JobStatus.FAILED))
    assert storage.written == [("j", JobStatus.FAILED)]


@pytest.mark.anyio
async def test_settle_waits_for_the_save_in_flight_when_cancelled(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    await job_routes._save_job_record(_record("j"), wait=False)
    assert await _wait_entered(storage)
    settle = asyncio.create_task(job_routes._settle_job_saves("j"))
    await asyncio.sleep(0)
    settle.cancel()
    await asyncio.sleep(0)
    storage.release.set()
    with pytest.raises(asyncio.CancelledError):
        await settle
    assert storage.written == [("j", JobStatus.RUNNING)]


@pytest.mark.anyio
async def test_closed_writer_cannot_spin_a_later_settle(
    storage: _RecordingStorage,
) -> None:
    await job_routes._save_job_record(_record("j"), wait=False)
    await job_routes._close_job_saves("j")
    # No writer left: a second close and a settle return at once.
    await job_routes._close_job_saves("j")
    await asyncio.wait_for(job_routes._settle_job_saves("j"), timeout=1)


@pytest.mark.anyio
async def test_a_failed_parent_save_stays_failed_after_an_earlier_child_save(
    storage: _RecordingStorage,
) -> None:
    # The probe: a child save in flight, a parent RUNNING snapshot queued
    # behind it, then a parent FAILED save. Every save goes through one
    # writer, the parent pending snapshot is replaced by FAILED, and FAILED
    # lands last and stays.
    storage.blocked = True
    child = _record("c1")
    parent = _record("p1")
    await job_routes._save_job_record(child, writer_key="p1", wait=False)
    assert await _wait_entered(storage)
    await job_routes._save_job_record(parent, writer_key="p1", wait=False)
    failed = parent.model_copy(update={"status": JobStatus.FAILED})
    await job_routes._save_job_record(failed, writer_key="p1")
    storage.release.set()
    await job_routes._close_job_saves("p1")
    assert storage.written == [
        ("c1", JobStatus.RUNNING),
        ("p1", JobStatus.FAILED),
    ]
    loaded = storage.load("p1")
    assert loaded is not None and loaded["status"] == JobStatus.FAILED


@pytest.mark.anyio
async def test_close_finishes_the_save_in_flight_and_the_pending_one(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    await job_routes._save_job_record(_record("j"), wait=False)
    assert await _wait_entered(storage)
    await job_routes._save_job_record(_record("j", JobStatus.COMPLETED), wait=False)
    closer = asyncio.create_task(job_routes._close_job_saves("j"))
    await asyncio.sleep(0.02)
    storage.release.set()
    await asyncio.wait_for(closer, timeout=5)
    assert "j" not in job_routes._save_writers
    assert storage.written == [("j", JobStatus.RUNNING), ("j", JobStatus.COMPLETED)]


@pytest.mark.anyio
async def test_shutdown_marks_running_jobs_failed_after_their_save_in_flight(
    storage: _RecordingStorage,
) -> None:
    # A parent's save is in flight when shutdown marks it failed: the FAILED
    # record replaces the pending snapshot and lands last, and no writer is
    # left behind.
    parent = _record("p")
    job_routes.jobs.clear()
    job_routes.jobs["p"] = parent
    storage.blocked = True
    await job_routes._save_job_record(parent, wait=False)
    assert await _wait_entered(storage)
    await job_routes._save_job_record(parent, wait=False)
    remainder = asyncio.create_task(
        job_routes.mark_running_jobs_failed("server shutdown")
    )
    await asyncio.sleep(0.02)
    storage.release.set()
    await asyncio.wait_for(remainder, timeout=5)
    assert job_routes._save_writers == {}
    loaded = storage.load("p")
    assert loaded is not None and loaded["status"] == JobStatus.FAILED
    assert storage.written == [("p", JobStatus.RUNNING), ("p", JobStatus.FAILED)]
    job_routes.jobs.clear()


@pytest.mark.anyio
async def test_a_failed_save_while_one_is_pending_writes_no_pending_snapshot(
    storage: _RecordingStorage,
) -> None:
    real_save = storage.save
    calls = {"n": 0}

    def fail_second(record: JobRecord) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("archive unavailable")
        real_save(record)

    storage.blocked = True
    await job_routes._save_job_record(_record("j"), wait=False)
    assert await _wait_entered(storage)
    await job_routes._save_job_record(_record("j", JobStatus.COMPLETED), wait=False)
    storage.save = fail_second  # type: ignore[method-assign]
    storage.release.set()
    with pytest.raises(RuntimeError, match="archive unavailable"):
        await job_routes._settle_job_saves("j")
    # The pending COMPLETED snapshot was not retried and did not overwrite
    # the last saved state.
    assert storage.written == [("j", JobStatus.RUNNING)]
    storage.save = real_save  # type: ignore[method-assign]
    # The failure handler can still write the FAILED record.
    await job_routes._save_job_record(_record("j", JobStatus.FAILED))
    assert storage.written == [("j", JobStatus.RUNNING), ("j", JobStatus.FAILED)]


@pytest.mark.anyio
async def test_restart_with_a_pending_snapshot_recovers_the_last_saved_state(
    storage: _RecordingStorage,
) -> None:
    # A save in flight lands, a newer COMPLETED snapshot is pending, and the
    # writer is cancelled as a crash or event-loop teardown does: the pending
    # snapshot is not written. A restarted server sees the last saved state
    # (RUNNING, no COMPLETED record) and recovers it.
    storage.blocked = True
    await job_routes._save_job_record(_record("j"), wait=False)
    assert await _wait_entered(storage)
    await job_routes._save_job_record(_record("j", JobStatus.COMPLETED), wait=False)
    writer = job_routes._writer_for("j")
    assert writer._task is not None
    writer._task.cancel()
    storage.release.set()
    for _ in range(200):
        if writer._idle():
            break
        await asyncio.sleep(0.01)
    assert writer._idle()
    assert storage.written == [("j", JobStatus.RUNNING)]
    # Simulate a restart: no in-memory jobs or writers.
    job_routes.jobs.clear()
    job_routes._save_writers.clear()
    affected = await job_routes.recover_in_flight_jobs(reason="restart")
    assert affected == 1
    loaded = storage.load("j")
    assert loaded is not None
    assert loaded["status"] == JobStatus.FAILED
    assert loaded["error"] == "restart"


@pytest.mark.anyio
async def test_parent_naming_a_child_is_written_after_the_child(
    storage: _RecordingStorage,
) -> None:
    # The reviewer's coalescing-order probe: round N's child save is in flight,
    # round N ends with the parent progress queued, then round N+1 queues the
    # new child and the parent naming it. The replaced parent snapshot moves to
    # the end of the pending order, so the parent never lands before a child it
    # names.
    parent = _record("p1")
    storage.blocked = True
    await job_routes._save_job_record(_record("c1"), writer_key="p1", wait=False)
    assert await _wait_entered(storage)
    await job_routes._save_job_record(parent, wait=False)
    await job_routes._save_job_record(_record("c2"), writer_key="p1", wait=False)
    parent.child_job_ids.append("c2")
    await job_routes._save_job_record(parent, wait=False)
    storage.blocked = False
    storage.release.set()
    await job_routes._settle_job_saves("p1")
    order = [job_id for job_id, _ in storage.written]
    assert order == ["c1", "c2", "p1"]
    loaded = storage.load("p1")
    assert loaded is not None
    assert loaded["child_job_ids"] == ["c2"]
