"""Tests for the ResourceRegistrar.reconcile startup sweep in main.lifespan."""

import datetime as dt
import logging
import threading
from collections.abc import Collection
from typing import Any

import pytest
from lumid_hooks import PrincipalContext, ResourceRef

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server import hooks
from lumilake_server.records import JobStatus, JobSummary
from lumilake_server.startup import reconcile_registrars
from lumilake_server.utils.job_storage import InMemoryJobStorage


def _make_storage_with_jobs(job_ids: list[str]) -> InMemoryJobStorage:
    storage = InMemoryJobStorage()
    for job_id in job_ids:
        storage._summaries[job_id] = JobSummary(
            job_id=job_id,
            org_id="org",
            user_id="user",
            status=JobStatus.COMPLETED,
            submitted_at=dt.datetime(2025, 1, 1, tzinfo=dt.UTC),
        )
    return storage


class _RecordingRegistrar:
    name = "recording"
    reconciled: list[Collection[ResourceRef]]

    def __init__(self) -> None:
        self.reconciled = []

    async def register(
        self,
        principal: PrincipalContext,
        resource: ResourceRef,
        logger: logging.Logger,
    ) -> None:
        pass

    async def deregister(
        self,
        principal: PrincipalContext,
        resource: ResourceRef,
        logger: logging.Logger,
    ) -> None:
        pass

    async def reconcile(
        self,
        resources: Collection[ResourceRef],
        logger: logging.Logger,
    ) -> None:
        self.reconciled.append(list(resources))


@pytest.mark.asyncio
async def test_reconcile_calls_registrars_with_job_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = _make_storage_with_jobs(["job-1", "job-2"])
    monkeypatch.setattr(job_storage_module, "_job_storage", storage)

    registrar = _RecordingRegistrar()
    monkeypatch.setattr(hooks, "RESOURCE_REGISTRARS", [registrar])

    logger = logging.getLogger("test.reconcile")
    await reconcile_registrars(logger)

    assert len(registrar.reconciled) == 1
    refs = registrar.reconciled[0]
    reconciled_ids = {r.id for r in refs}
    assert reconciled_ids == {"job-1", "job-2"}
    assert all(r.kind == "job" for r in refs)


@pytest.mark.asyncio
async def test_reconcile_continues_on_registrar_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = _make_storage_with_jobs(["job-x"])
    monkeypatch.setattr(job_storage_module, "_job_storage", storage)

    class _FailingRegistrar:
        name = "failing"

        async def register(self, *_: Any, **__: Any) -> None:
            pass

        async def deregister(self, *_: Any, **__: Any) -> None:
            pass

        async def reconcile(
            self,
            resources: Collection[ResourceRef],
            logger: logging.Logger,
        ) -> None:
            raise RuntimeError("db unavailable")

    failing = _FailingRegistrar()
    recording = _RecordingRegistrar()
    monkeypatch.setattr(hooks, "RESOURCE_REGISTRARS", [failing, recording])

    logger = logging.getLogger("test.reconcile")
    await reconcile_registrars(logger)

    assert len(recording.reconciled) == 1


@pytest.mark.asyncio
async def test_reconcile_empty_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    storage = _make_storage_with_jobs([])
    monkeypatch.setattr(job_storage_module, "_job_storage", storage)

    registrar = _RecordingRegistrar()
    monkeypatch.setattr(hooks, "RESOURCE_REGISTRARS", [registrar])

    logger = logging.getLogger("test.reconcile")
    await reconcile_registrars(logger)

    assert registrar.reconciled[0] == []


@pytest.mark.asyncio
async def test_reconcile_reads_the_index_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # iter_summaries is a blocking blob read that can wait minutes out on a
    # 503; running it on the startup loop would hold up every other request.
    storage = _make_storage_with_jobs(["job-1"])
    read_threads: list[threading.Thread] = []
    real_iter = storage.iter_summaries

    def _recording_iter(*args: Any, **kwargs: Any) -> Any:
        read_threads.append(threading.current_thread())
        return real_iter(*args, **kwargs)

    storage.iter_summaries = _recording_iter  # type: ignore[method-assign]
    monkeypatch.setattr(job_storage_module, "_job_storage", storage)

    registrar = _RecordingRegistrar()
    monkeypatch.setattr(hooks, "RESOURCE_REGISTRARS", [registrar])

    await reconcile_registrars(logging.getLogger("test.reconcile"))

    assert read_threads
    assert read_threads[0] is not threading.main_thread()
    assert {r.id for r in registrar.reconciled[0]} == {"job-1"}
