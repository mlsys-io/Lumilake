"""Fetching a job's spans together with its FlowMesh workflows' spans."""

import logging
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from flowmesh.exceptions import FlowMeshConnectionError, NotFoundError

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.records import JobStatus
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.routes import trace as trace_routes_module
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.server.test_job_spans import (
    _flowmesh_span_parser,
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
        missing: set[str] | None = None,
    ) -> None:
        self._rows = rows_by_workflow
        self._missing = missing or set()
        self.calls: list[tuple[str, str]] = []

    async def fetch(self, workflow_id: str, trace_type: Any) -> Any:
        self.calls.append((workflow_id, str(trace_type)))
        if workflow_id in self._missing:
            raise NotFoundError(
                f"workflow {workflow_id} not found",
                status_code=404,
                method="GET",
                url=f"/traces/workflows/{workflow_id}/{trace_type}",
            )
        for row in self._rows.get(workflow_id, []):
            yield row


class _FakeTraceFlowMesh:
    def __init__(
        self,
        rows_by_workflow: dict[str, list[dict[str, Any]]],
        missing: set[str] | None = None,
    ) -> None:
        self.traces = _FakeTraces(rows_by_workflow, missing)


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


@pytest.mark.anyio
async def test_fetch_returns_both_sides_and_flowmesh_parses_every_row(
    storage: InMemoryJobStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    parser = _flowmesh_span_parser()
    _seed_spans_job(storage, "req-1", trace_ids=["wf-1"], child_job_ids=["req-2"])
    storage.save_spans("req-2", _rows_jsonl(_otlp_rows("req-2")))
    flowmesh_rows = _otlp_rows("wf-1")
    fake_fm = _FakeTraceFlowMesh({"wf-1": flowmesh_rows})
    monkeypatch.setattr(trace_routes_module, "flowmesh_for", lambda _request: fake_fm)
    app = _spans_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/trace/jobs/req-1/spans", headers=_AUTH)
    assert response.status_code == 200
    lines = [line for line in response.text.splitlines() if line.strip()]
    assert len(lines) == 6
    for line in lines:
        parser.parse_otel_json(line)
    assert fake_fm.traces.calls == [("wf-1", "spans")]


@pytest.mark.anyio
async def test_missing_flowmesh_workflow_names_the_workflow(
    storage: InMemoryJobStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_spans_job(storage, "req-missing", trace_ids=["wf-gone"])
    fake_fm = _FakeTraceFlowMesh({}, missing={"wf-gone"})
    monkeypatch.setattr(trace_routes_module, "flowmesh_for", lambda _request: fake_fm)
    app = _spans_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/trace/jobs/req-missing/spans", headers=_AUTH)
    assert response.status_code == 404
    assert "wf-gone" in response.text


@pytest.mark.anyio
async def test_unreadable_flowmesh_workflow_is_an_error(
    storage: InMemoryJobStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_spans_job(storage, "req-err", trace_ids=["wf-1"])

    class _BrokenTraces:
        async def fetch(self, workflow_id: str, trace_type: Any) -> Any:
            raise FlowMeshConnectionError("connection lost")
            yield {}

    class _BrokenFlowMesh:
        traces = _BrokenTraces()

    monkeypatch.setattr(
        trace_routes_module, "flowmesh_for", lambda _request: _BrokenFlowMesh()
    )
    app = _spans_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/trace/jobs/req-err/spans", headers=_AUTH)
    assert response.status_code == 502
    assert "wf-1" in response.text
