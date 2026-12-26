"""Fetching a job's spans together with its FlowMesh workflows' spans."""

import json
import logging
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from flowmesh.exceptions import (
    AuthenticationError,
    FlowMeshConnectionError,
    NotFoundError,
)

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.records import JobStatus
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.routes import trace as trace_routes_module
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.server.test_job_spans import (
    _assert_flowmesh_shape,
    _otlp_rows,
    _record,
    _rows_jsonl,
)

pytestmark = [
    pytest.mark.usefixtures("reset_hooks"),
    pytest.mark.usefixtures("anyio_backend"),
]


class _FakeTraces:
    def __init__(
        self,
        rows_by_workflow: dict[str, list[dict[str, Any]]],
        errors: dict[str, Exception] | None = None,
    ) -> None:
        self._rows = rows_by_workflow
        self._errors = errors or {}
        self.calls: list[tuple[str, str]] = []

    async def fetch(self, workflow_id: str, trace_type: Any) -> Any:
        self.calls.append((workflow_id, str(trace_type)))
        if workflow_id in self._errors:
            raise self._errors[workflow_id]
        for row in self._rows.get(workflow_id, []):
            yield row


class _FakeTraceFlowMesh:
    def __init__(
        self,
        rows_by_workflow: dict[str, list[dict[str, Any]]],
        errors: dict[str, Exception] | None = None,
    ) -> None:
        self.traces = _FakeTraces(rows_by_workflow, errors)


def _spans_app() -> FastAPI:
    app = FastAPI()
    app.state.logger = logging.getLogger("test.job_spans")
    app.include_router(trace_routes_module.router)
    return app


def _seed_spans_job(
    storage: InMemoryJobStorage,
    job_id: str,
    *,
    trace_ids: list[str],
    child_job_ids: list[str] | None = None,
) -> None:
    record = _record(
        job_id,
        status=JobStatus.COMPLETED,
        trace_ids=trace_ids,
        child_job_ids=child_job_ids or [],
    )
    storage.save(record)
    storage.save_spans(job_id, _rows_jsonl(_otlp_rows(job_id)))


_AUTH = {"Authorization": "Bearer token"}


@pytest.fixture
def storage(monkeypatch: pytest.MonkeyPatch) -> InMemoryJobStorage:
    store = InMemoryJobStorage()
    job_storage_module._job_storage = store
    job_routes_module._job_storage = store
    job_routes_module.jobs.clear()
    return store


async def _get_spans(
    monkeypatch: pytest.MonkeyPatch, job_id: str, fake_fm: _FakeTraceFlowMesh
) -> httpx.Response:
    monkeypatch.setattr(trace_routes_module, "flowmesh_for", lambda _request: fake_fm)
    transport = httpx.ASGITransport(app=_spans_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get(f"/trace/jobs/{job_id}/spans", headers=_AUTH)


@pytest.mark.anyio
async def test_fetch_returns_both_sides_and_flowmesh_parses_every_row(
    storage: InMemoryJobStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_spans_job(storage, "req-1", trace_ids=["wf-1"], child_job_ids=["req-2"])
    _seed_spans_job(storage, "req-2", trace_ids=[])
    fake_fm = _FakeTraceFlowMesh({"wf-1": _otlp_rows("wf-1")})
    response = await _get_spans(monkeypatch, "req-1", fake_fm)
    assert response.status_code == 200
    rows = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert len(rows) == 6
    _assert_flowmesh_shape(rows)
    assert fake_fm.traces.calls == [("wf-1", "spans")]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (
            NotFoundError(
                "gone", status_code=404, method="GET", url="/traces/wf/x/spans"
            ),
            404,
        ),
        (
            AuthenticationError(
                "denied", status_code=401, method="GET", url="/traces/wf/x/spans"
            ),
            502,
        ),
        (FlowMeshConnectionError("connection lost"), 502),
    ],
    ids=["missing", "auth", "connection"],
)
async def test_unreadable_flowmesh_workflow_is_an_error(
    storage: InMemoryJobStorage,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status_code: int,
) -> None:
    _seed_spans_job(storage, "req-err", trace_ids=["wf-1"])
    fake_fm = _FakeTraceFlowMesh({"wf-1": []}, errors={"wf-1": error})
    response = await _get_spans(monkeypatch, "req-err", fake_fm)
    assert response.status_code == status_code
    assert "wf-1" in response.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status", [JobStatus.PENDING, JobStatus.RUNNING], ids=["pending", "running"]
)
async def test_unfinished_job_answers_409_and_asks_no_workflow(
    storage: InMemoryJobStorage,
    monkeypatch: pytest.MonkeyPatch,
    status: JobStatus,
) -> None:
    storage.save(_record("req-live", status=status, trace_ids=["wf-1"]))
    fake_fm = _FakeTraceFlowMesh({"wf-1": _otlp_rows("wf-1")})
    response = await _get_spans(monkeypatch, "req-live", fake_fm)
    assert response.status_code == 409
    assert response.json() == {"detail": "job not finished yet"}
    assert fake_fm.traces.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status",
    [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED],
    ids=["completed", "failed", "cancelled"],
)
async def test_finished_job_still_fetches_its_spans(
    storage: InMemoryJobStorage,
    monkeypatch: pytest.MonkeyPatch,
    status: JobStatus,
) -> None:
    storage.save(_record("req-done", status=status, trace_ids=["wf-1"]))
    storage.save_spans("req-done", _rows_jsonl(_otlp_rows("req-done")))
    fake_fm = _FakeTraceFlowMesh({"wf-1": _otlp_rows("wf-1")})
    response = await _get_spans(monkeypatch, "req-done", fake_fm)
    assert response.status_code == 200
    assert len([line for line in response.text.splitlines() if line.strip()]) == 4
    assert fake_fm.traces.calls == [("wf-1", "spans")]


@pytest.mark.anyio
async def test_missing_child_record_is_an_error_naming_the_child(
    storage: InMemoryJobStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_spans_job(storage, "req-parent", trace_ids=[], child_job_ids=["req-lost"])
    response = await _get_spans(monkeypatch, "req-parent", _FakeTraceFlowMesh({}))
    assert response.status_code == 502
    assert "req-lost" in response.text
