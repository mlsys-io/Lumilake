"""A restart sweeps journaled row services of interrupted jobs."""

from typing import Any

import httpx
import pytest
from flowmesh import AsyncFlowMesh

from lumilake_server.records import JobRecord, JobStatus
from lumilake_server.routes import jobs as jobs_routes
from lumilake_server.runtime.row_journal import (
    JournalService,
    ManifestService,
    RowJournalManifest,
    load_manifests,
    parse_manifest,
)
from lumilake_server.runtime.row_services import sweep_journaled_services
from lumilake_server.schemas.io import LocationType, S3Location
from lumilake_server.utils import job_storage as job_storage_module
from lumilake_server.utils.job_storage import InMemoryJobStorage


def _seed(storage: InMemoryJobStorage, job_id: str, status: str) -> None:
    storage.save(
        JobRecord(
            job_id=job_id,
            status=JobStatus(status),
            submitted_at="2026-05-25T00:00:00+00:00",
            inputs={},
            output_location={
                "graph": S3Location(type=LocationType.S3, prefix=f"{job_id}/out.txt")
            },
        )
    )


def _write_manifest(
    storage: InMemoryJobStorage,
    job_id: str,
    execution_id: str,
    services: tuple[ManifestService, ...],
) -> str:
    manifest = RowJournalManifest(
        execution_id=execution_id,
        job_id=job_id,
        segments=(),
        services=services,
    )
    key = f"row-journal/{execution_id}/manifest.json"
    storage.save_blob(
        key,
        manifest.model_dump_json().encode("utf-8"),
        "application/json",
    )
    return key


@pytest.mark.asyncio
async def test_recover_sweeps_journaled_services_of_failed_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = InMemoryJobStorage()
    _seed(storage, "interrupted", "running")
    _seed(storage, "finished", "completed")
    _write_manifest(
        storage,
        "interrupted",
        "exec-1",
        (
            ManifestService(
                service=JournalService.SERVE,
                plan_id="p1",
                submit_id="sub-serve",
                workflow_id="wf-serve",
                task_id="tsk-serve",
            ),
            ManifestService(
                service=JournalService.PYTHON,
                plan_id="p1",
                submit_id="sub-python",
                workflow_id="wf-python",
                task_id="tsk-python",
            ),
        ),
    )
    _write_manifest(
        storage,
        "finished",
        "exec-2",
        (
            ManifestService(
                service=JournalService.SERVE,
                plan_id="p1",
                submit_id="sub-finished",
                workflow_id="wf-finished",
                task_id="tsk-finished",
            ),
        ),
    )
    cancelled: list[str] = []

    class _Workflows:
        async def cancel(self, workflow_id: str) -> None:
            cancelled.append(workflow_id)

    class _Fm:
        workflows = _Workflows()

    monkeypatch.setattr(jobs_routes, "_job_storage", storage)
    monkeypatch.setattr(job_storage_module, "_job_storage", storage)
    monkeypatch.setattr(jobs_routes, "jobs", {})
    monkeypatch.setattr(jobs_routes, "flowmesh_for_server", lambda: _Fm())
    affected = await jobs_routes.recover_in_flight_jobs(reason="restart")
    assert affected == 1
    assert sorted(cancelled) == ["wf-python", "wf-serve"]


@pytest.mark.asyncio
async def test_sweep_journaled_services_cancels_started_and_discovered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lumilake_server.runtime import row_services

    cancelled: list[str] = []
    discovered: list[tuple[str, str]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        assert request.method == "POST", request.method
        assert path.startswith("/api/v1/workflows/"), path
        assert path.endswith("/cancel"), path
        workflow_id = path.split("/workflows/", 1)[1].rsplit("/", 1)[0]
        cancelled.append(workflow_id)
        return httpx.Response(
            200,
            json={
                "workflow_id": workflow_id,
                "task_ids": [],
                "submitted_at": "2026-12-21T00:00:00Z",
                "updated_at": "2026-12-21T00:00:00Z",
                "status": "CANCELLED",
                "dispatched_tasks": [],
                "completed_tasks": [],
                "failed_tasks": [],
                "cancelled_tasks": [],
            },
        )

    flowmesh = AsyncFlowMesh(
        base_url="http://fm",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )

    async def _find(
        flowmesh: Any, submit_id: str, since: Any
    ) -> tuple[str, str] | None:
        discovered.append((submit_id, str(since)))
        return ("wf-discovered", "tsk-discovered")

    monkeypatch.setattr(row_services, "find_submitted_workflow", _find)
    services = (
        ManifestService(
            service=JournalService.SERVE,
            plan_id="p1",
            submit_id="sub-started",
            workflow_id="wf-started",
            task_id="tsk-started",
        ),
        ManifestService(
            service=JournalService.PYTHON,
            plan_id="p1",
            submit_id="sub-issued",
            workflow_id=None,
            task_id=None,
        ),
    )
    swept = await sweep_journaled_services(flowmesh, services)
    assert swept == 2
    assert cancelled == ["wf-started", "wf-discovered"]
    assert len(discovered) == 1


@pytest.mark.asyncio
async def test_load_manifests_returns_stored_manifests() -> None:
    storage = InMemoryJobStorage()
    manifest = RowJournalManifest(execution_id="exec-3", job_id="job-1")
    body = manifest.model_dump_json().encode("utf-8")
    storage.save_blob("row-journal/exec-3/manifest.json", body, "application/json")
    manifests = await load_manifests(storage)
    assert [m.execution_id for m in manifests] == ["exec-3"]
    assert isinstance(manifests[0], RowJournalManifest)
    assert parse_manifest(body) == manifests[0]
