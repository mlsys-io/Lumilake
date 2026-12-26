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
async def test_a_save_runs_in_the_background_and_the_next_waits_for_it(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    first = _record("j")
    await job_routes._save_job_record(first, wait=False)
    assert await _wait_entered(storage)
    # The background save has not finished, and the call returned.
    assert storage.written == []
    # A second save waits for the one in flight before it starts, so the two
    # can never land out of order.
    storage.blocked = False
    second = _record("j", JobStatus.COMPLETED)
    await job_routes._save_job_record(second, wait=False)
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

    def fail(record: JobRecord) -> None:
        raise RuntimeError("archive unavailable")

    storage.save = fail  # type: ignore[method-assign]
    await job_routes._save_job_record(_record("j"), wait=False)
    with pytest.raises(RuntimeError, match="archive unavailable"):
        await job_routes._save_job_record(_record("j", JobStatus.FAILED))
    # No queued snapshot was saved after the failure.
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
    # The probe: a child save in flight, a parent RUNNING snapshot behind it,
    # then a direct parent FAILED save. Every save goes through one writer, so
    # the FAILED record lands last and stays.
    storage.blocked = True
    child = _record("c1")
    parent = _record("p1")
    await job_routes._save_job_record(child, writer_key="p1", wait=False)
    assert await _wait_entered(storage)
    queued_parent = asyncio.create_task(
        job_routes._save_job_record(parent, writer_key="p1", wait=False)
    )
    await asyncio.sleep(0.02)
    assert not queued_parent.done()
    storage.blocked = False
    await queued_parent
    failed = parent.model_copy(update={"status": JobStatus.FAILED})
    await job_routes._save_job_record(failed, writer_key="p1")
    await job_routes._close_job_saves("p1")
    assert storage.written == [
        ("c1", JobStatus.RUNNING),
        ("p1", JobStatus.RUNNING),
        ("p1", JobStatus.FAILED),
    ]
    loaded = storage.load("p1")
    assert loaded is not None and loaded["status"] == JobStatus.FAILED


@pytest.mark.anyio
async def test_close_on_shutdown_finishes_the_save_in_flight(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    await job_routes._save_job_record(_record("j"), wait=False)
    assert await _wait_entered(storage)
    closer = asyncio.create_task(job_routes._close_job_saves("j"))
    await asyncio.sleep(0.02)
    assert not closer.done()
    storage.release.set()
    await asyncio.wait_for(closer, timeout=5)
    assert "j" not in job_routes._save_writers
    assert storage.written == [("j", JobStatus.RUNNING)]


@pytest.mark.anyio
async def test_shutdown_marks_running_jobs_failed_after_their_save_in_flight(
    storage: _RecordingStorage,
) -> None:
    # A parent's save is in flight when shutdown marks it failed: the FAILED
    # record waits for it and lands last, and no writer is left behind.
    parent = _record("p")
    job_routes.jobs.clear()
    job_routes.jobs["p"] = parent
    storage.blocked = True
    await job_routes._save_job_record(parent, wait=False)
    assert await _wait_entered(storage)
    remainder = asyncio.create_task(
        job_routes.mark_running_jobs_failed("server shutdown")
    )
    await asyncio.sleep(0.02)
    assert not remainder.done()
    storage.release.set()
    await asyncio.wait_for(remainder, timeout=5)
    assert job_routes._save_writers == {}
    loaded = storage.load("p")
    assert loaded is not None and loaded["status"] == JobStatus.FAILED
    assert storage.written[-1] == ("p", JobStatus.FAILED)
    job_routes.jobs.clear()
