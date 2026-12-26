"""A dynamic round's saves finish in the background; the next round starts at once."""

import asyncio
import threading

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

    def _save_locked(self, record: JobRecord) -> None:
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
def storage(monkeypatch: pytest.MonkeyPatch) -> _RecordingStorage:
    storage = _RecordingStorage()
    job_storage_module._job_storage = storage
    job_routes._job_storage = storage
    job_routes._save_writers.clear()
    return storage


@pytest.mark.anyio
async def test_submit_returns_before_the_save_and_saves_land_in_order(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    first = _record("j")
    await job_routes._submit_save(first)
    assert await _wait_entered(storage)
    second = _record("j", JobStatus.COMPLETED)
    second.result = None
    await job_routes._submit_save(second)
    # submit did not wait for the blocked first save
    assert storage.written == []
    storage.release.set()
    await job_routes._settle_job_saves("j")
    assert storage.written == [("j", JobStatus.RUNNING), ("j", JobStatus.COMPLETED)]
    loaded = storage.load("j")
    assert loaded is not None and loaded["status"] == JobStatus.COMPLETED


@pytest.mark.anyio
async def test_failed_save_raises_on_settle(storage: _RecordingStorage) -> None:
    def fail(record: JobRecord) -> None:
        raise RuntimeError("archive unavailable")

    storage.save = fail  # type: ignore[method-assign]
    await job_routes._submit_save(_record("j"))
    with pytest.raises(RuntimeError, match="archive unavailable"):
        await job_routes._settle_job_saves("j")


@pytest.mark.anyio
async def test_settle_waits_for_the_save_in_flight_when_cancelled(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    await job_routes._submit_save(_record("j"))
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
async def test_next_round_starts_while_the_previous_save_is_blocked(
    storage: _RecordingStorage,
) -> None:
    # Round 1's child record save blocks; round 2 must still start executing.
    storage.blocked = True
    first = _record("p")
    await job_routes._submit_save(first, writer_key="p")
    assert await _wait_entered(storage)
    # A second submit under the same writer returns without waiting for it.
    await job_routes._submit_save(_record("c", JobStatus.RUNNING), writer_key="p")
    storage.release.set()
    await job_routes._settle_job_saves("p")
    assert [status for _, status in storage.written] == [
        JobStatus.RUNNING,
        JobStatus.RUNNING,
    ]


@pytest.mark.anyio
async def test_direct_save_lands_after_queued_saves(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    await job_routes._submit_save(_record("j"))
    assert await _wait_entered(storage)
    cancelled = _record("j", JobStatus.CANCELLED)
    direct = asyncio.create_task(job_routes._save_job_record(cancelled))
    await asyncio.sleep(0)
    storage.release.set()
    await direct
    assert storage.written == [("j", JobStatus.RUNNING), ("j", JobStatus.CANCELLED)]


@pytest.mark.anyio
async def test_writer_cancelled_at_shutdown_settles_queued_saves(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    await job_routes._submit_save(_record("j"))
    assert await _wait_entered(storage)
    await job_routes._submit_save(_record("j", JobStatus.COMPLETED))
    writer = job_routes._writer_for("j")
    assert writer._task is not None
    writer._task.cancel()
    storage.release.set()
    # The writer lets the save in flight finish and frees the queued ones, so
    # settle returns instead of waiting forever.
    await writer.settle()
    assert storage.written == [("j", JobStatus.RUNNING)]


@pytest.mark.anyio
async def test_submit_waits_when_the_queue_is_full(
    storage: _RecordingStorage,
) -> None:
    storage.blocked = True
    await job_routes._submit_save(_record("j"))
    assert await _wait_entered(storage)
    for _ in range(job_routes._MAX_PENDING_JOB_SAVES):
        await job_routes._submit_save(_record("j"))
    extra = asyncio.create_task(job_routes._submit_save(_record("j")))
    await asyncio.sleep(0.05)
    assert not extra.done()
    storage.release.set()
    await asyncio.wait_for(extra, timeout=5)
    await job_routes._settle_job_saves("j")
    # The blocked save plus the queue limit plus the one that waited for room.
    assert len(storage.written) == job_routes._MAX_PENDING_JOB_SAVES + 2


@pytest.mark.anyio
async def test_failed_background_save_fails_the_loop(
    storage: _RecordingStorage,
) -> None:
    calls = {"n": 0}
    real_save = storage.save

    def fail_second(record: JobRecord) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("archive unavailable")
        real_save(record)

    storage.save = fail_second  # type: ignore[method-assign]
    await job_routes._submit_save(_record("j"))
    await job_routes._submit_save(_record("j", JobStatus.COMPLETED))
    with pytest.raises(RuntimeError, match="archive unavailable"):
        await job_routes._settle_job_saves("j")
    assert storage.load("j") is not None
