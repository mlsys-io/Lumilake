"""One telemetry fetch per job: Lumilake rows, dynamic children and FlowMesh."""

import asyncio
import datetime as dt
import json
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from lumid_hooks import PrincipalContext

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.records import JobRecord, JobStatus
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.runtime.protocol import (
    LumilakeResponse,
    Priority,
    RequestCancelledError,
)
from lumilake_server.schemas.io import LocationType, S3Location
from lumilake_server.utils.job_storage import InMemoryJobStorage
from lumilake_server.utils.spans import JobSpans, job_span_context, span

pytestmark = [
    pytest.mark.usefixtures("reset_hooks"),
    pytest.mark.usefixtures("anyio_backend"),
]

# Fields FlowMesh's server-side ``Span.parse_otel_json`` requires in a row.
_OTEL_ROW_KEYS = {"name", "context", "parent_id", "start_time", "end_time", "status"}


def _assert_flowmesh_shape(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        assert _OTEL_ROW_KEYS <= set(row)
        assert row["context"]["trace_id"].startswith("0x")
        assert row["context"]["span_id"].startswith("0x")
        assert row["start_time"].endswith("Z") and row["end_time"].endswith("Z")


def _record(job_id: str, **changes: Any) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        status=changes.pop("status", JobStatus.RUNNING),
        submitted_at="2026-01-01T00:00:00+00:00",
        started_at="2026-01-01T00:00:00+00:00",
        inputs={},
        output_location={"g": S3Location(type=LocationType.S3, prefix="out/")},
        **changes,
    )


class _FakeFm:
    async def _retrieve(self, workflow_id: str) -> Any:
        await asyncio.sleep(0.1)
        return SimpleNamespace(completed_tasks=[])

    def __init__(self) -> None:
        self.workflows = SimpleNamespace(retrieve=self._retrieve)


def _fake_server(
    *,
    fail: bool = False,
    cancel: bool = False,
    trace_ids: list[str] | None = None,
) -> Any:
    async def execute(*args: Any, **kwargs: Any) -> LumilakeResponse:
        await asyncio.sleep(0.1)
        if cancel:
            raise RequestCancelledError("cancelled")
        if fail:
            raise RuntimeError("execute failed")
        return LumilakeResponse(outputs={})

    def parse_query(graph_specs: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.1)
        return graph_specs

    return SimpleNamespace(
        runtime_manager=SimpleNamespace(
            set_dispatch_token=lambda *a: None, set_api_credential=lambda *a: None
        ),
        parse_query=parse_query,
        execute=execute,
        trace_ids_for_request=lambda job_id: list(trace_ids or []),
        workflow_dispatches_for_request=lambda request_id: [],
        task_ids_for_request=lambda request_id: {},
        optimization_seconds_for_request=lambda job_id: 0.0,
        selection_seconds_for_request=lambda job_id: 0.0,
        clustering_seconds_for_request=lambda job_id: 0.0,
        release_request_workflows=lambda job_id: None,
    )


def _wire_fake_job(
    monkeypatch: pytest.MonkeyPatch, store: InMemoryJobStorage, server: Any
) -> None:
    job_storage_module._job_storage = store
    job_routes_module._job_storage = store
    job_routes_module.jobs.clear()
    monkeypatch.setattr(
        job_routes_module, "build_request_data_profile_tasks", lambda **_: []
    )
    monkeypatch.setattr(job_routes_module, "emit_usage", AsyncMock(return_value=None))
    monkeypatch.setattr(
        job_routes_module, "register_resource", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        job_routes_module, "flowmesh_for_token", lambda _token: _FakeFm()
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: server),
    )

    def _store_artifacts(job_id: str, payload: Any) -> Any:
        time.sleep(0.1)
        return payload

    async def _dump_output_locations(**kwargs: Any) -> None:
        await asyncio.sleep(0.1)

    monkeypatch.setattr(job_routes_module, "_store_artifacts", _store_artifacts)
    monkeypatch.setattr(
        job_routes_module, "_dump_output_locations", _dump_output_locations
    )


@pytest.fixture
def storage(monkeypatch: pytest.MonkeyPatch) -> InMemoryJobStorage:
    store = InMemoryJobStorage()
    _wire_fake_job(monkeypatch, store, _fake_server())
    return store


def _principal() -> PrincipalContext:
    return PrincipalContext(
        principal_id="p1",
        external_id="u1",
        org_id="o1",
        principal_type="user",
        scopes=["admin"],
    )


async def _run_fake_job(
    monkeypatch: pytest.MonkeyPatch,
    storage: InMemoryJobStorage,
    job_id: str,
    server: Any,
) -> bytes:
    _wire_fake_job(monkeypatch, storage, server)
    await job_routes_module._run_with_spans(
        JobSpans(job_id),
        job_routes_module._run_job(
            job_id=job_id,
            graph_specs={},
            workflow_slices={},
            record=_record(job_id),
            priority=Priority.MEDIUM,
            principal=_principal(),
            runtime_token=None,
            trace_id=job_id,
        ),
    )
    rows = storage.get_spans(job_id)
    assert rows is not None
    return rows


def _rows(rows: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in rows.decode().splitlines() if line]


@pytest.mark.anyio
async def test_failed_job_still_has_its_spans_file(
    monkeypatch: pytest.MonkeyPatch, storage: InMemoryJobStorage
) -> None:
    rows = await _run_fake_job(
        monkeypatch, storage, "req-failed", _fake_server(fail=True)
    )
    parsed = _rows(rows)
    record = storage.load("req-failed")
    assert record is not None
    assert record["status"] == "failed"
    assert any(row["name"] == "job" for row in parsed)
    execute = next(row for row in parsed if row["name"] == "execute")
    assert execute["status"]["status_code"] == "ERROR"


@pytest.mark.anyio
async def test_cancelled_job_still_has_its_spans_file(
    monkeypatch: pytest.MonkeyPatch, storage: InMemoryJobStorage
) -> None:
    rows = await _run_fake_job(
        monkeypatch, storage, "req-cancelled", _fake_server(cancel=True)
    )
    record = storage.load("req-cancelled")
    assert record is not None
    assert record["status"] == "cancelled"
    assert any(row["name"] == "job" for row in _rows(rows))


@pytest.mark.anyio
async def test_phases_cover_most_of_the_root_span(
    monkeypatch: pytest.MonkeyPatch, storage: InMemoryJobStorage
) -> None:
    rows = await _run_fake_job(
        monkeypatch, storage, "req-phases", _fake_server(trace_ids=["wf-1"])
    )
    parsed = _rows(rows)
    _assert_flowmesh_shape(parsed)
    root = next(row for row in parsed if row["name"] == "job")
    assert root["parent_id"] is None
    root_id = root["context"]["span_id"]
    child_names = {row["name"] for row in parsed if row["name"] != "job"}
    assert {
        "parse_graph_build",
        "execute",
        "archive",
        "output_dump",
        "terminal_accounting",
    } <= child_names

    def _ts(value: str) -> dt.datetime:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))

    root_span = (_ts(root["end_time"]) - _ts(root["start_time"])).total_seconds()
    covered = sum(
        (_ts(row["end_time"]) - _ts(row["start_time"])).total_seconds()
        for row in parsed
        if row["parent_id"] == root_id
    )
    assert covered / root_span >= 0.95


def _otlp_rows(job_id: str) -> list[dict[str, Any]]:
    spans = JobSpans(job_id)
    child = spans.start_span("phase", job=job_id)
    child.end()
    spans.close()
    return _rows(spans.rows_jsonl())


def _rows_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")


class _SpanOnSaveStorage(InMemoryJobStorage):
    """``save_spans`` records a ``blob_write`` span, as the archive backend does."""

    def save_spans(self, job_id: str, data: bytes) -> str:
        with span(
            "blob_write",
            logger=self.logger,
            key=f"{job_id}/spans.jsonl",
            bytes=len(data),
        ):
            return super().save_spans(job_id, data)


@pytest.mark.anyio
async def test_child_spans_write_is_not_in_the_parent_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _SpanOnSaveStorage()
    _wire_fake_job(monkeypatch, store, _fake_server())
    parent = JobSpans("req-parent")
    with job_span_context(parent):
        await _run_fake_job(monkeypatch, store, "req-child", _fake_server())
    parent.close()
    assert "blob_write" not in [row["name"] for row in _rows(parent.rows_jsonl())]
    assert store.get_spans("req-child") is not None
