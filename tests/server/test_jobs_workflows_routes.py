"""Coverage for the per-job FlowMesh workflow + log proxy routes."""

import datetime as dt
import io
import json
import logging
import tarfile
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from flowmesh.exceptions import APIError, FlowMeshConnectionError, NotFoundError
from flowmesh.models.result import ResultEnvelope

import lumilake_server.utils.job_storage as job_storage_module
from lumilake import LogEvent
from lumilake_server.middleware import TraceIdMiddleware
from lumilake_server.records import JobRecord, JobStatus, record_from_payload
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.runtime.protocol import LumilakeResponse
from lumilake_server.runtime.record_store import (
    EffectVersions,
    RecordAddress,
    RecordEntry,
    RecordIndex,
    RecordIndexEntry,
    RecordRealization,
    RecordSource,
    digest_of,
    entry_digest,
    entry_object_name,
    index_object_name,
)
from lumilake_server.schemas.dispatch import WorkflowDispatch
from lumilake_server.schemas.io import LocationType, S3Location
from lumilake_server.schemas.progress import ProgressStep, RuntimeStatus
from lumilake_server.schemas.record import StoreRefusal
from lumilake_server.utils.job_storage import InMemoryJobStorage

pytestmark = [
    pytest.mark.usefixtures("reset_hooks"),
    pytest.mark.usefixtures("anyio_backend"),
]


class _FakeWorkflow:
    def __init__(
        self,
        workflow_id: str,
        status: str = "COMPLETED",
        completed_tasks: list[str] | None = None,
    ) -> None:
        self.workflow_id = workflow_id
        self.status = status
        self.submitted_at = "2026-05-31T00:00:00Z"
        self.task_ids = [
            "tsk-00000001",
            "tsk-00000002",
            "tsk-00000003",
            "tsk-00000004",
            "tsk-00000005",
        ]
        self.completed_tasks = completed_tasks if completed_tasks is not None else []
        self.failed_tasks = ["tsk-00000005"]


def _log_event(message: str) -> LogEvent:
    """A FlowMesh log event as the SDK hands it back."""
    return LogEvent(
        ts="2026-05-31T00:00:00Z",
        workflow_id="wf-1",
        task_id="tsk-0000000a",
        worker_id="w-1",
        level="INFO",
        stream="stdout",
        message=message,
    )


class _FakeLogEntry:
    def __init__(self, cursor: str, message: str) -> None:
        self.cursor = cursor
        self.event = _log_event(message)


class _FakeLogQueryResponse:
    def __init__(self, entries: list[_FakeLogEntry], next_cursor: str | None) -> None:
        self.entries = entries
        self.next_cursor = next_cursor
        self.prev_cursor = None


class _FakeWorkflows:
    def __init__(
        self,
        workflows: dict[str, _FakeWorkflow],
        logs_result: _FakeLogQueryResponse,
        stream_entries: list[_FakeLogEntry] | None = None,
        stream_error: Exception | None = None,
    ) -> None:
        self._workflows = workflows
        self._logs_result = logs_result
        self._stream_entries = stream_entries or []
        self._stream_error = stream_error
        self.retrieve_calls: list[str] = []
        self.log_calls: list[tuple[str, int, str | None, str | None]] = []
        self.stream_calls: list[tuple[str, str | None]] = []

    async def retrieve(self, workflow_id: str) -> _FakeWorkflow:
        self.retrieve_calls.append(workflow_id)
        if workflow_id in self._workflows:
            return self._workflows[workflow_id]
        raise NotFoundError(
            f"workflow {workflow_id} not found",
            status_code=404,
            method="GET",
            url=f"/workflows/{workflow_id}",
        )

    async def get_logs(
        self,
        workflow_id: str,
        limit: int = 200,
        before: str | None = None,
        after: str | None = None,
    ) -> _FakeLogQueryResponse:
        self.log_calls.append((workflow_id, limit, before, after))
        return self._logs_result

    async def stream_logs(
        self, workflow_id: str, cursor: str | None = None
    ) -> AsyncIterator[_FakeLogEntry]:
        self.stream_calls.append((workflow_id, cursor))
        for entry in self._stream_entries:
            yield entry
        if self._stream_error is not None:
            raise self._stream_error


class _FakeHttpxResponse:
    def __init__(self, content: bytes, status_code: int = 200) -> None:
        self.content = content
        self.status_code = status_code

    def json(self) -> Any:
        return json.loads(self.content)


class _FakeResults:
    def __init__(
        self,
        results: dict[str, Any],
        errors: dict[str, Exception] | None = None,
    ) -> None:
        self._results = results
        self._errors = errors or {}
        self.retrieve_calls: list[str] = []

    async def retrieve(self, task_id: str) -> Any:
        self.retrieve_calls.append(task_id)
        if task_id in self._errors:
            raise self._errors[task_id]
        if task_id in self._results:
            return ResultEnvelope.model_validate(
                {"task_id": task_id, "result": self._results[task_id]}
            ).result
        raise NotFoundError(
            f"task {task_id} not found",
            status_code=404,
            method="GET",
            url=f"/results/{task_id}",
        )


class _FakeFlowMesh:
    def __init__(
        self,
        workflows: _FakeWorkflows,
        task_log_bytes: dict[str, bytes] | None = None,
        task_log_errors: dict[str, Exception] | None = None,
        workflow_errors: dict[str, Exception] | None = None,
        task_results: dict[str, Any] | None = None,
        task_result_errors: dict[str, Exception] | None = None,
    ) -> None:
        self.workflows = workflows
        self._task_log_bytes: dict[str, bytes] = task_log_bytes or {}
        self._task_log_errors: dict[str, Exception] = task_log_errors or {}
        self._workflow_errors: dict[str, Exception] = workflow_errors or {}
        self.results = _FakeResults(task_results or {}, task_result_errors)
        self.raw_calls: list[tuple[str, str]] = []

    async def _request_raw(self, method: str, path: str) -> _FakeHttpxResponse:
        self.raw_calls.append((method, path))
        if path.startswith("/workflows/"):
            workflow_id = path.split("/workflows/", 1)[-1]
            if workflow_id in self._workflow_errors:
                raise self._workflow_errors[workflow_id]
            wf = self.workflows._workflows.get(workflow_id)
            if wf is None:
                raise NotFoundError(
                    f"workflow {workflow_id} not found",
                    status_code=404,
                    method=method,
                    url=path,
                )
            payload = {
                "workflow_id": wf.workflow_id,
                "status": wf.status,
                "submitted_at": wf.submitted_at,
                "task_ids": wf.task_ids,
                "completed_tasks": wf.completed_tasks,
                "failed_tasks": wf.failed_tasks,
            }
            return _FakeHttpxResponse(json.dumps(payload).encode())
        task_id = path.split("/results/", 1)[-1].split("/logs")[0]
        if task_id in self._task_log_errors:
            raise self._task_log_errors[task_id]
        if task_id in self._task_log_bytes:
            return _FakeHttpxResponse(self._task_log_bytes[task_id])
        raise NotFoundError(
            f"task {task_id} not found",
            status_code=404,
            method=method,
            url=path,
        )


def _api_result(
    task_id: str,
    usage: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "task_type": "api",
        "executor": "x",
        "method": "GET",
        "url": "http://x",
        "status_code": 200,
        "usage_summary": usage,
    }


def _inference_result(
    task_id: str,
    usage: dict[str, Any] | None,
    children: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"task_type": "inference", "usage": usage}
    if children:
        payload["children"] = children
    return payload


def _echo_result(task_id: str) -> dict[str, Any]:
    return {"task_type": "echo"}


def _skip_result(task_id: str) -> dict[str, Any]:
    return {}


def _unknown_result(task_id: str) -> dict[str, Any]:
    return {"task_type": "quantum_thing"}


def _api_usage(
    prompt: int,
    completion: int,
    reasoning: int = 0,
    calls: int = 1,
    retries: int = 0,
    truncated: int = 0,
    wall: float = 1.0,
) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "calls": calls,
        "retries": retries,
        "truncated_calls": truncated,
        "wall_sec": wall,
    }


def _gen_usage(
    prompt: int,
    completion: int,
    num_requests: int,
    latency: float,
) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "num_requests": num_requests,
        "latency_sec": latency,
    }


@pytest.fixture
def job_routes() -> Any:
    storage = InMemoryJobStorage()
    job_storage_module._job_storage = storage
    job_routes_module.jobs.clear()
    job_routes_module._job_storage = storage
    return job_routes_module


@pytest.fixture
def app(job_routes: Any) -> FastAPI:
    application = FastAPI()
    application.state.logger = logging.getLogger("test.jobs_workflows_routes")
    application.state.background_tasks = set()
    application.add_middleware(TraceIdMiddleware)
    application.include_router(job_routes.router)
    return application


def _seed_job(job_routes: Any, job_id: str, trace_ids: list[str]) -> None:
    record = JobRecord(
        job_id=job_id,
        status=JobStatus.COMPLETED,
        submitted_at=dt.datetime.now(dt.UTC).isoformat(),
        inputs={},
        output_location={"out": S3Location(type=LocationType.S3, prefix="x/y")},
        org_id="demo",
        user_id="alice@example.com",
    )
    record.trace_ids = trace_ids
    job_routes.jobs[job_id] = record
    job_routes._job_storage.save(record)


@pytest.mark.anyio
async def test_get_job_returns_workflow_dispatches(
    app: FastAPI, job_routes: Any
) -> None:
    """GET /api/v1/jobs/{job_id} returns the persisted dispatch rows."""
    record = JobRecord(
        job_id="j-dispatch",
        status=JobStatus.COMPLETED,
        submitted_at=dt.datetime.now(dt.UTC).isoformat(),
        inputs={},
        output_location={"out": S3Location(type=LocationType.S3, prefix="x/y")},
        org_id="demo",
        user_id="alice@example.com",
    )
    record.workflow_dispatches = [
        WorkflowDispatch(
            workflow_id="wf-1",
            graph_name="ga",
            public_graph_name="shared",
            slice_index=0,
            slice_start=0,
            slice_length=1,
            total_length=1,
            enqueued_at=100.0,
            dispatched_at=101.0,
            miss_count=0,
            batch_id="batch-1",
            execution_request_id="exec-1",
            batch_workflow_ids=["wf-1"],
            workers=["cpu-0"],
            flowmesh_workflow_ids=["fm-1"],
        )
    ]
    job_routes.jobs["j-dispatch"] = record
    job_routes._job_storage.save(record)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-dispatch", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    rows = resp.json()["data"]["workflow_dispatches"]
    assert len(rows) == 1
    row = rows[0]
    assert row["workflow_id"] == "wf-1"
    assert row["batch_id"] == "batch-1"
    assert row["batch_workflow_ids"] == ["wf-1"]
    assert row["workers"] == ["cpu-0"]
    assert row["flowmesh_workflow_ids"] == ["fm-1"]
    assert row["enqueued_at"] == 100.0
    assert row["dispatched_at"] == 101.0


@pytest.mark.anyio
async def test_lineage_reads_a_stored_chain(app: FastAPI, job_routes: Any) -> None:
    """A record's chain comes back level by level from the archive alone, each entry
    naming the job, task and round that produced it; an unknown record is 404."""
    job_id = "job-lineage"
    _seed_job(job_routes, job_id, [])
    storage = job_routes._job_storage

    def entry(op: str, *, task_id: str, round_number: int, producer: Any) -> Any:
        address = RecordAddress(op=op, record="a", round=round_number)
        inputs = [] if producer is None else [producer.digest]
        values = [] if producer is None else [producer.value_digest or ""]
        value = {"id": "a", "text": "ONE"} if producer is None else {}
        return RecordEntry(
            digest=entry_digest(
                spec_digest=digest_of({"op": op}),
                address=address,
                input_digests=inputs,
                input_values=values,
                realization=RecordRealization(),
                versions=EffectVersions(),
            ),
            address=address,
            spec_digest=digest_of({"op": op}),
            value=value,
            value_digest=digest_of(value),
            input_digests=inputs,
            input_values=values,
            source=RecordSource(
                job=job_id, round=round_number, task_id=task_id, member_jobs=[job_id]
            ),
            written_at=0.0,
        )

    upstream = entry("Mark", task_id="task-mark", round_number=0, producer=None)
    consumer = entry("Join", task_id="task-join", round_number=2, producer=upstream)
    for item in (upstream, consumer):
        storage.save_blob(
            entry_object_name(item.digest), item.body(), "application/json"
        )
    storage.save_blob(
        index_object_name(job_id),
        RecordIndex(
            job=job_id,
            entries=[
                RecordIndexEntry(
                    op=item.address.op,
                    record=item.address.record,
                    round=item.address.round,
                    digest=item.digest,
                )
                for item in (upstream, consumer)
            ],
        ).body(),
        "application/json",
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": "Bearer token"},
    ) as client:
        found = await client.get(
            f"/jobs/{job_id}/lineage", params={"op": "Join", "record": "a"}
        )
        missing = await client.get(
            f"/jobs/{job_id}/lineage", params={"op": "Join", "record": "zzz"}
        )
    entries = found.json()["data"]["entries"]
    assert [(item["op"], item["round"]) for item in entries] == [
        ("Join", 2),
        ("Mark", 0),
    ]
    assert entries[0]["task_id"] == "task-join"
    assert missing.status_code == 404


@pytest.mark.anyio
async def test_get_job_reports_a_refused_store_write(
    app: FastAPI, job_routes: Any
) -> None:
    """A refused record write reaches the job response and survives a storage
    reload, naming the op, key and round so the submitter learns it."""
    record = JobRecord(
        job_id="j-refused",
        status=JobStatus.COMPLETED,
        submitted_at=dt.datetime.now(dt.UTC).isoformat(),
        inputs={},
        output_location={"out": S3Location(type=LocationType.S3, prefix="x/y")},
        org_id="demo",
        user_id="alice@example.com",
        store_refusals=[
            StoreRefusal(
                op="ClashPrep",
                record="k1",
                round=0,
                reason="op 'ClashPrep' has two records under key 'k1' at round 0",
            )
        ],
    )
    job_routes._job_storage.save(record)
    job_routes.jobs.clear()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-refused", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    (refusal,) = resp.json()["data"]["store_refusals"]
    assert (refusal["op"], refusal["record"], refusal["round"]) == (
        "ClashPrep",
        "k1",
        0,
    )


@pytest.mark.anyio
async def test_get_job_reloads_workflow_dispatches_from_storage(
    app: FastAPI, job_routes: Any
) -> None:
    """Rows survive a storage reload: JobRecord(**loaded) rehydrates the dicts
    back into WorkflowDispatch with every field equal."""
    record = JobRecord(
        job_id="j-dispatch-reload",
        status=JobStatus.COMPLETED,
        submitted_at=dt.datetime.now(dt.UTC).isoformat(),
        inputs={},
        output_location={"out": S3Location(type=LocationType.S3, prefix="x/y")},
        org_id="demo",
        user_id="alice@example.com",
    )
    row = WorkflowDispatch(
        workflow_id="wf-1",
        graph_name="ga",
        public_graph_name="shared",
        slice_index=0,
        slice_start=0,
        slice_length=1,
        total_length=1,
        enqueued_at=100.0,
        dispatched_at=101.0,
        miss_count=2,
        batch_id="batch-1",
        execution_request_id="exec-1",
        batch_workflow_ids=["wf-1"],
        workers=["cpu-0"],
        flowmesh_workflow_ids=["fm-1"],
    )
    record.workflow_dispatches = [row]
    job_routes._job_storage.save(record)
    # Drop the in-memory copy so the GET forces a storage reload.
    job_routes.jobs.clear()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-dispatch-reload", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    rows = resp.json()["data"]["workflow_dispatches"]
    assert len(rows) == 1
    assert rows[0] == row.model_dump()


@pytest.mark.anyio
async def test_list_workflows_fans_over_trace_ids(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    fake_workflows = _FakeWorkflows(
        workflows={
            "wf-1": _FakeWorkflow("wf-1", "COMPLETED"),
            "wf-2": _FakeWorkflow("wf-2", "RUNNING"),
        },
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: _FakeFlowMesh(fake_workflows),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    body = resp.json()["data"]
    assert body["job_id"] == "j-1"
    assert sorted(w["workflow_id"] for w in body["workflows"]) == ["wf-1", "wf-2"]
    # Each workflow is retrieved exactly once: once for status, and the
    # already-retrieved workflow is reused for the usage path.
    assert fake_workflows.retrieve_calls == ["wf-1", "wf-2"]


@pytest.mark.anyio
async def test_list_workflows_empty_when_no_trace_ids(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_job(job_routes, "j-empty", [])

    def _no_fm(_request: Any) -> Any:
        raise AssertionError("flowmesh_for must not be called when no trace ids")

    monkeypatch.setattr(job_routes_module, "flowmesh_for", _no_fm)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-empty/workflows", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    assert resp.json()["data"]["workflows"] == []


@pytest.mark.anyio
async def test_list_workflows_passes_usage_through(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-workflow usage is passed through, including a batched classification
    pass's pooling usage; null when no task reports usage."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2", "wf-3", "wf-4"])
    wf1 = _FakeWorkflow(
        "wf-1", "COMPLETED", completed_tasks=["tsk-00000001", "tsk-00000002"]
    )
    wf2 = _FakeWorkflow("wf-2", "COMPLETED", completed_tasks=["tsk-00000003"])
    wf3 = _FakeWorkflow(
        "wf-3", "COMPLETED", completed_tasks=["tsk-00000004", "tsk-00000005"]
    )
    wf4 = _FakeWorkflow("wf-4", "COMPLETED", completed_tasks=["tsk-00000006"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1, "wf-2": wf2, "wf-3": wf3, "wf-4": wf4},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
            "tsk-00000002": _echo_result("tsk-00000002"),
            "tsk-00000003": _unknown_result("tsk-00000003"),
            "tsk-00000004": {
                "task_type": "classification",
                "usage": {
                    "prompt_tokens": 20,
                    "total_tokens": 20,
                    "num_requests": 2,
                    "latency_sec": 0.5,
                },
            },
            "tsk-00000005": {
                "task_type": "classification",
                "usage": {
                    "prompt_tokens": 30,
                    "total_tokens": 30,
                    "num_requests": 3,
                    "latency_sec": 1.25,
                },
            },
            "tsk-00000006": {"task_type": "classification"},
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    workflows = {w["workflow_id"]: w for w in resp.json()["data"]["workflows"]}
    assert workflows["wf-1"]["usage"] == {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "reasoning_tokens": 10,
        "calls": 4,
        "retries": 2,
        "truncated_calls": 0,
        "wall_sec": 3.5,
    }
    assert workflows["wf-3"]["usage"] == {
        "prompt_tokens": 50,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "calls": 5,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 1.75,
    }
    assert workflows["wf-2"]["usage"] is None
    assert workflows["wf-4"]["usage"] is None


@pytest.mark.anyio
async def test_list_workflows_keeps_workflow_when_task_result_vanished(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task result FlowMesh no longer has must not drop the workflow from
    the listing; it is still listed with status/counts and null usage."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    wf1 = _FakeWorkflow(
        "wf-1", "COMPLETED", completed_tasks=["tsk-00000001", "tsk-00000002"]
    )
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    workflows = resp.json()["data"]["workflows"]
    assert len(workflows) == 1
    assert workflows[0]["workflow_id"] == "wf-1"
    assert workflows[0]["status"] == "COMPLETED"
    assert workflows[0]["succeeded_count"] == 2
    assert workflows[0]["usage"] is None


@pytest.mark.anyio
async def test_list_workflows_skips_workflow_when_retrieve_not_found(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A NotFoundError from the workflow retrieve itself skips the workflow."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    workflows = resp.json()["data"]["workflows"]
    assert [w["workflow_id"] for w in workflows] == ["wf-1"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc",
    [
        APIError(
            "upstream failure", status_code=500, method="GET", url="/workflows/wf-1"
        ),
        FlowMeshConnectionError("down"),
        httpx.ReadTimeout("timed out"),
    ],
)
async def test_list_workflows_upstream_error_returns_502(
    app: FastAPI,
    job_routes: Any,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    """APIError, FlowMeshConnectionError and httpx.TransportError from the
    workflow retrieve all map to 502, not an unhandled 500."""
    _seed_job(job_routes, "j-1", ["wf-1"])

    class _RaisingWorkflows(_FakeWorkflows):
        def __init__(self) -> None:
            super().__init__(
                workflows={},
                logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
            )

        async def retrieve(self, workflow_id: str) -> Any:
            raise exc

    fake_fm = _FakeFlowMesh(_RaisingWorkflows())
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 502
    assert resp.json()["detail"] == "upstream workflow enumeration failed"


def _completed_status() -> RuntimeStatus:
    return RuntimeStatus(execution=ProgressStep(completed=True))


class _FakeProgressServer:
    is_started = True

    def __init__(
        self,
        payload: RuntimeStatus | None,
        task_ids_by_request: dict[str, dict[str, list[str]]] | None = None,
    ) -> None:
        self._payload = payload
        self._task_ids_by_request = task_ids_by_request or {}

    async def get_request_status(self, job_id: str) -> RuntimeStatus | None:
        return self._payload

    def task_ids_for_request(self, request_id: str) -> dict[str, list[str]]:
        return self._task_ids_by_request.get(request_id, {})


@pytest.mark.anyio
async def test_progress_sums_usage_over_workflows(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Job progress sums usage over the workflows' task results."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    wf2 = _FakeWorkflow("wf-2", "COMPLETED", completed_tasks=["tsk-00000002"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1, "wf-2": wf2},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
            "tsk-00000002": _inference_result(
                "tsk-00000002",
                _gen_usage(200, 25, num_requests=2, latency=1.5),
            ),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    usage = resp.json()["data"]["progress"]["usage"]
    assert usage == {
        "prompt_tokens": 300,
        "completion_tokens": 75,
        "reasoning_tokens": 10,
        "calls": 6,
        "retries": 2,
        "truncated_calls": 0,
        "wall_sec": 5.0,
    }


@pytest.mark.anyio
async def test_progress_merged_inference_parent_not_double_counted(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A merged inference parent subtracts its children's shares."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow(
        "wf-1", "COMPLETED", completed_tasks=["tsk-parent", "tsk-child"]
    )
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-parent": _inference_result(
                "tsk-parent",
                _gen_usage(100, 200, num_requests=4, latency=10.0),
                children={
                    "tsk-child": {
                        "task_type": "inference",
                        "usage": _gen_usage(30, 50, num_requests=1, latency=2.0),
                    }
                },
            ),
            "tsk-child": _inference_result(
                "tsk-child",
                _gen_usage(30, 50, num_requests=1, latency=2.0),
            ),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    usage = resp.json()["data"]["progress"]["usage"]
    # parent own share (100-30, 200-50, 4-1, 10.0-2.0) + child (30, 50, 1, 2.0)
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 200,
        "reasoning_tokens": 0,
        "calls": 4,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 10.0,
    }


@pytest.mark.anyio
async def test_progress_usage_restricted_to_owned_tasks_in_shared_workflow(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two jobs sharing one FlowMesh workflow each report only their own
    tasks' usage, never the batch total."""
    _seed_job(job_routes, "j-a", ["wf-1"])
    _seed_job(job_routes, "j-b", ["wf-1"])
    job_routes.jobs["j-a"].status = JobStatus.RUNNING
    job_routes.jobs["j-b"].status = JobStatus.RUNNING
    job_routes.jobs["j-a"].job_task_ids = {
        "wf-1": ["tsk-a", "tsk-a-child", "tsk-echo-a"]
    }
    job_routes.jobs["j-b"].job_task_ids = {"wf-1": ["tsk-b"]}
    wf1 = _FakeWorkflow(
        "wf-1",
        "COMPLETED",
        completed_tasks=["tsk-a", "tsk-a-child", "tsk-echo-a", "tsk-b", "tsk-c"],
    )
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            # job-a: merged parent tsk-a (4 calls batch total) + child tsk-a-child
            # (1 call); subtraction must only read the child it owns.
            "tsk-a": _inference_result(
                "tsk-a",
                _gen_usage(100, 200, num_requests=4, latency=10.0),
                children={
                    "tsk-a-child": {
                        "task_type": "inference",
                        "usage": _gen_usage(30, 50, num_requests=1, latency=2.0),
                    }
                },
            ),
            "tsk-a-child": _inference_result(
                "tsk-a-child",
                _gen_usage(30, 50, num_requests=1, latency=2.0),
            ),
            "tsk-echo-a": _echo_result("tsk-echo-a"),
            # job-b: a plain api call, 2 calls.
            "tsk-b": _api_result(
                "tsk-b",
                _api_usage(200, 25, reasoning=0, calls=2, retries=0, wall=1.5),
            ),
            # tsk-c belongs to no job here (a third job in the batch); neither
            # j-a nor j-b may count its usage.
            "tsk-c": _api_result(
                "tsk-c",
                _api_usage(50, 10, reasoning=0, calls=10, retries=0, wall=1.0),
            ),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp_a = await client.get(
            "/jobs/j-a/progress", headers={"Authorization": "Bearer token"}
        )
        resp_b = await client.get(
            "/jobs/j-b/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp_a.status_code == 200
    assert resp_b.status_code == 200
    # j-a: parent own share (100-30, 200-50, 4-1, 10.0-2.0) + owned child
    # (30, 50, 1, 2.0); echo contributes none; tsk-c excluded.
    usage_a = resp_a.json()["data"]["progress"]["usage"]
    assert usage_a == {
        "prompt_tokens": 100,
        "completion_tokens": 200,
        "reasoning_tokens": 0,
        "calls": 4,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 10.0,
    }
    # j-b: only its own api call.
    usage_b = resp_b.json()["data"]["progress"]["usage"]
    assert usage_b == {
        "prompt_tokens": 200,
        "completion_tokens": 25,
        "reasoning_tokens": 0,
        "calls": 2,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 1.5,
    }
    # The unowned task was never fetched: per-job usage must not even read
    # another job's task result.
    assert "tsk-c" not in fake_fm.results.retrieve_calls


@pytest.mark.anyio
async def test_progress_usage_reads_ownership_from_runtime_manager_while_running(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A running coalesced job has no persisted trace or task ids yet and
    reports only the tasks the runtime manager says it owns."""
    _seed_job(job_routes, "j-a", [])
    _seed_job(job_routes, "j-b", [])
    job_routes.jobs["j-a"].status = JobStatus.RUNNING
    job_routes.jobs["j-b"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow(
        "wf-1",
        "COMPLETED",
        completed_tasks=["tsk-a", "tsk-b", "tsk-c"],
    )
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-a": _api_result(
                "tsk-a",
                _api_usage(100, 50, reasoning=0, calls=2, retries=0, wall=1.0),
            ),
            "tsk-b": _api_result(
                "tsk-b",
                _api_usage(200, 25, reasoning=0, calls=2, retries=0, wall=1.5),
            ),
            "tsk-c": _api_result(
                "tsk-c",
                _api_usage(50, 10, reasoning=0, calls=10, retries=0, wall=1.0),
            ),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(
            lambda cls: _FakeProgressServer(
                _completed_status(),
                task_ids_by_request={
                    "j-a": {"wf-1": ["tsk-a"]},
                    "j-b": {"wf-1": ["tsk-b"]},
                },
            )
        ),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp_a = await client.get(
            "/jobs/j-a/progress", headers={"Authorization": "Bearer token"}
        )
        resp_b = await client.get(
            "/jobs/j-b/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp_a.status_code == 200
    assert resp_b.status_code == 200
    usage_a = resp_a.json()["data"]["progress"]["usage"]
    assert usage_a == {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "reasoning_tokens": 0,
        "calls": 2,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 1.0,
    }
    usage_b = resp_b.json()["data"]["progress"]["usage"]
    assert usage_b == {
        "prompt_tokens": 200,
        "completion_tokens": 25,
        "reasoning_tokens": 0,
        "calls": 2,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 1.5,
    }
    # tsk-c belongs to no job here; neither job may count it.
    assert "tsk-c" not in fake_fm.results.retrieve_calls


@pytest.mark.anyio
async def test_progress_skipped_task_contributes_nothing(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A condition-skipped task contributes nothing, not null."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow(
        "wf-1", "COMPLETED", completed_tasks=["tsk-00000001", "tsk-skip"]
    )
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
            "tsk-skip": _skip_result("tsk-skip"),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    usage = resp.json()["data"]["progress"]["usage"]
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "reasoning_tokens": 10,
        "calls": 4,
        "retries": 2,
        "truncated_calls": 0,
        "wall_sec": 3.5,
    }


@pytest.mark.anyio
async def test_progress_no_model_task_contributes_nothing(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A no-model task (echo) contributes nothing, not null."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow(
        "wf-1", "COMPLETED", completed_tasks=["tsk-00000001", "tsk-echo"]
    )
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
            "tsk-echo": _echo_result("tsk-echo"),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    usage = resp.json()["data"]["progress"]["usage"]
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "reasoning_tokens": 10,
        "calls": 4,
        "retries": 2,
        "truncated_calls": 0,
        "wall_sec": 3.5,
    }


@pytest.mark.anyio
async def test_progress_usage_null_when_task_unmappable(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unmappable model-calling task makes the job usage null."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    wf2 = _FakeWorkflow("wf-2", "COMPLETED", completed_tasks=["tsk-00000002"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1, "wf-2": wf2},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
            "tsk-00000002": _unknown_result("tsk-00000002"),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    assert resp.json()["data"]["progress"]["usage"] is None


@pytest.mark.anyio
async def test_progress_terminal_usage_survives_persistence(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A terminal job's usage is read from the persisted record, not FlowMesh."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    record = job_routes.jobs["j-1"]
    record.status = JobStatus.COMPLETED
    record.progress.usage = job_routes_module.WorkflowUsage(
        prompt_tokens=100,
        completion_tokens=50,
        reasoning_tokens=10,
        calls=4,
        retries=2,
        truncated_calls=0,
        wall_sec=3.5,
    )
    job_routes._job_storage.save(record)

    def _no_fm(_request: Any) -> Any:
        raise AssertionError("flowmesh_for must not be called for a terminal job")

    monkeypatch.setattr(job_routes_module, "flowmesh_for", _no_fm)
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(None)),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    usage = resp.json()["data"]["progress"]["usage"]
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "reasoning_tokens": 10,
        "calls": 4,
        "retries": 2,
        "truncated_calls": 0,
        "wall_sec": 3.5,
    }


@pytest.mark.anyio
async def test_persist_terminal_usage_null_on_fetch_error(
    job_routes: Any,
) -> None:
    """An upstream error at terminal time persists null, not a partial sum."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    record = job_routes.jobs["j-1"]
    record.status = JobStatus.COMPLETED
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    wf2 = _FakeWorkflow("wf-2", "COMPLETED", completed_tasks=["tsk-00000002"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1, "wf-2": wf2},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
        },
        task_result_errors={
            "tsk-00000002": APIError(
                "upstream failure",
                status_code=500,
                method="GET",
                url="/results/tsk-00000002",
            )
        },
    )
    await job_routes_module._persist_terminal_usage(
        record, fake_fm, logging.getLogger("test")
    )
    assert record.progress.usage is None


@pytest.mark.anyio
async def test_persist_terminal_usage_null_on_not_found(
    job_routes: Any,
) -> None:
    """A task result FlowMesh no longer knows at terminal time persists null."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    record = job_routes.jobs["j-1"]
    record.status = JobStatus.COMPLETED
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    wf2 = _FakeWorkflow("wf-2", "COMPLETED", completed_tasks=["tsk-00000002"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1, "wf-2": wf2},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
        },
    )
    await job_routes_module._persist_terminal_usage(
        record, fake_fm, logging.getLogger("test")
    )
    assert record.progress.usage is None


@pytest.mark.anyio
async def test_progress_live_null_when_task_result_vanished(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A vanished task result makes the live job usage null, not a partial sum."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    wf2 = _FakeWorkflow("wf-2", "COMPLETED", completed_tasks=["tsk-00000002"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1, "wf-2": wf2},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    assert resp.json()["data"]["progress"]["usage"] is None


@pytest.mark.anyio
async def test_progress_live_null_when_api_task_usage_missing(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An API task with no usage makes the live job usage null."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    wf2 = _FakeWorkflow("wf-2", "COMPLETED", completed_tasks=["tsk-00000002"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1, "wf-2": wf2},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
            "tsk-00000002": _api_result("tsk-00000002", None),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    assert resp.json()["data"]["progress"]["usage"] is None


@pytest.mark.anyio
async def test_persist_terminal_usage_null_when_api_task_usage_missing(
    job_routes: Any,
) -> None:
    """An API task with no usage at terminal time persists null."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    record = job_routes.jobs["j-1"]
    record.status = JobStatus.COMPLETED
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    wf2 = _FakeWorkflow("wf-2", "COMPLETED", completed_tasks=["tsk-00000002"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1, "wf-2": wf2},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_results={
            "tsk-00000001": _api_result(
                "tsk-00000001",
                _api_usage(100, 50, reasoning=10, calls=4, retries=2, wall=3.5),
            ),
            "tsk-00000002": _api_result("tsk-00000002", None),
        },
    )
    await job_routes_module._persist_terminal_usage(
        record, fake_fm, logging.getLogger("test")
    )
    assert record.progress.usage is None


@pytest.mark.anyio
async def test_progress_live_no_stale_value_when_usage_now_null(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job whose task now reports unmappable usage ends null, not stale total."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    record = job_routes.jobs["j-1"]
    record.status = JobStatus.RUNNING
    record.progress.usage = job_routes_module.WorkflowUsage(
        prompt_tokens=100,
        completion_tokens=50,
        reasoning_tokens=10,
        calls=4,
        retries=2,
        truncated_calls=0,
        wall_sec=3.5,
    )
    job_routes._job_storage.save(record)
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={"tsk-00000001": _unknown_result("tsk-00000001")},
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    assert resp.json()["data"]["progress"]["usage"] is None


@pytest.mark.anyio
async def test_progress_all_zero_tasks_give_zero_total(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All-zero task usage gives an all-zero job total, not null."""
    _seed_job(job_routes, "j-1", ["wf-1", "wf-2"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    zero = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "calls": 0,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 0.0,
    }
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    wf2 = _FakeWorkflow("wf-2", "COMPLETED", completed_tasks=["tsk-00000002"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1, "wf-2": wf2},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": _api_result("tsk-00000001", zero),
            "tsk-00000002": _api_result("tsk-00000002", zero),
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    usage = resp.json()["data"]["progress"]["usage"]
    assert usage == zero


@pytest.mark.anyio
async def test_progress_malformed_result_returns_502(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed task result from FlowMesh returns 502."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_results={
            "tsk-00000001": {
                "task_type": "api",
                "executor": "x",
                "method": "GET",
                "url": "http://x",
                "status_code": 200,
                "usage_summary": {"prompt_tokens": "not-an-int"},
            }
        },
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 502


@pytest.mark.anyio
async def test_persist_terminal_usage_null_on_connection_error(
    job_routes: Any,
) -> None:
    """A FlowMeshConnectionError at terminal time persists null."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    record = job_routes.jobs["j-1"]
    record.status = JobStatus.COMPLETED
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_result_errors={"tsk-00000001": FlowMeshConnectionError("down")},
    )
    await job_routes_module._persist_terminal_usage(
        record, fake_fm, logging.getLogger("test")
    )
    assert record.progress.usage is None


@pytest.mark.anyio
async def test_progress_live_connection_error_returns_502(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FlowMeshConnectionError on the live path returns 502."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_result_errors={"tsk-00000001": FlowMeshConnectionError("down")},
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 502


@pytest.mark.anyio
async def test_persist_terminal_usage_null_on_read_timeout(
    job_routes: Any,
) -> None:
    """A httpx.ReadTimeout at terminal time persists null."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    record = job_routes.jobs["j-1"]
    record.status = JobStatus.COMPLETED
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_result_errors={"tsk-00000001": httpx.ReadTimeout("timed out")},
    )
    await job_routes_module._persist_terminal_usage(
        record, fake_fm, logging.getLogger("test")
    )
    assert record.progress.usage is None


@pytest.mark.anyio
async def test_progress_live_read_timeout_returns_502(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A httpx.ReadTimeout on the live path returns 502."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": wf1},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(
        fake_workflows,
        task_result_errors={"tsk-00000001": httpx.ReadTimeout("timed out")},
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: fake_fm,
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 502


@pytest.mark.anyio
async def test_progress_live_empty_job_gives_zero_total(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job with no workflows gets an all-zero usage, not null."""
    _seed_job(job_routes, "j-1", [])
    job_routes.jobs["j-1"].status = JobStatus.RUNNING
    fake_workflows = _FakeWorkflows(
        workflows={},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: _FakeFlowMesh(fake_workflows),
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _FakeProgressServer(_completed_status())),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    usage = resp.json()["data"]["progress"]["usage"]
    assert usage == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "calls": 0,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 0.0,
    }


@pytest.mark.anyio
async def test_progress_cancelled_job_keeps_persisted_usage(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled job's progress keeps the terminal usage the job runner
    persisted before cancellation, rather than returning a blank record."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    record = job_routes.jobs["j-1"]
    record.status = JobStatus.CANCELLED
    record.progress.usage = job_routes_module.WorkflowUsage(
        prompt_tokens=44,
        completion_tokens=105,
        reasoning_tokens=97,
        calls=2,
        retries=0,
        truncated_calls=0,
        wall_sec=1.05,
    )
    job_routes._job_storage.save(record)

    def _no_fm(_request: Any) -> Any:
        raise AssertionError("flowmesh_for must not be called for a cancelled job")

    monkeypatch.setattr(job_routes_module, "flowmesh_for", _no_fm)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 200
    usage = resp.json()["data"]["progress"]["usage"]
    assert usage == {
        "prompt_tokens": 44,
        "completion_tokens": 105,
        "reasoning_tokens": 97,
        "calls": 2,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 1.05,
    }


@pytest.mark.anyio
async def test_get_logs_forwards_cursor_params(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_job(job_routes, "j-1", ["wf-1"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": _FakeWorkflow("wf-1")},
        logs_result=_FakeLogQueryResponse(
            entries=[_FakeLogEntry("c1", "hello"), _FakeLogEntry("c2", "world")],
            next_cursor="c2",
        ),
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: _FakeFlowMesh(fake_workflows),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-1/logs",
            params={"limit": 50, "after": "c0"},
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 200
    body = resp.json()["data"]
    assert body["job_id"] == "j-1"
    assert body["workflow_id"] == "wf-1"
    assert body["next_cursor"] == "c2"
    assert [e["event"]["message"] for e in body["entries"]] == ["hello", "world"]
    assert fake_workflows.log_calls == [("wf-1", 50, None, "c0")]


@pytest.mark.anyio
async def test_get_logs_workflow_not_in_job_returns_404(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """workflow_id not in job's trace_ids must yield 404 with the canonical message."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-other": _FakeWorkflow("wf-other")},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: _FakeFlowMesh(fake_workflows),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-other/logs",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 404
    assert "wf-other" in resp.json()["detail"]
    assert (
        fake_workflows.log_calls == []
    ), "get_logs must not be called for foreign workflow"


@pytest.mark.anyio
async def test_stream_logs_emits_sse_events(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_job(job_routes, "j-1", ["wf-1"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": _FakeWorkflow("wf-1")},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
        stream_entries=[
            _FakeLogEntry("c1", "first"),
            _FakeLogEntry("c2", "second"),
        ],
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: _FakeFlowMesh(fake_workflows),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-1/logs/stream",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")
    raw = resp.text
    data_lines = [
        line[len("data:") :].strip()
        for line in raw.splitlines()
        if line.startswith("data:")
    ]
    messages = [json.loads(d)["event"]["message"] for d in data_lines if d]
    assert messages == ["first", "second"]


@pytest.mark.anyio
async def test_stream_logs_ownership_check_before_stream(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ownership check must fire before opening the upstream stream."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    fake_workflows = _FakeWorkflows(
        workflows={},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: _FakeFlowMesh(fake_workflows),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-foreign/logs/stream",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 404
    assert fake_workflows.stream_calls == []


@pytest.mark.anyio
async def test_list_workflows_unknown_job_returns_404(app: FastAPI) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/nope/workflows", headers={"Authorization": "Bearer token"}
        )
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_download_logs_returns_tar_with_task_files(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_job(job_routes, "j-1", ["wf-1"])
    content_t1 = b'{"message": "task1-log"}\n'
    content_t2 = b'{"message": "task2-log"}\n'
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": _FakeWorkflow("wf-1")},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_workflows._workflows["wf-1"].task_ids = ["tsk-00000001", "tsk-00000002"]
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_log_bytes={"tsk-00000001": content_t1, "tsk-00000002": content_t2},
    )
    monkeypatch.setattr(job_routes_module, "flowmesh_for", lambda _request: fake_fm)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-1/logs/download",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/x-tar"
    assert "wf-1-logs.tar" in resp.headers.get("content-disposition", "")

    buf = io.BytesIO(resp.content)
    with tarfile.open(fileobj=buf, mode="r") as tf:
        names = tf.getnames()
        assert sorted(names) == ["tsk-00000001-logs.jsonl", "tsk-00000002-logs.jsonl"]
        member = tf.extractfile("tsk-00000001-logs.jsonl")
        assert member is not None
        assert member.read() == content_t1
        member = tf.extractfile("tsk-00000002-logs.jsonl")
        assert member is not None
        assert member.read() == content_t2


@pytest.mark.anyio
async def test_download_logs_skips_missing_task_archives(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_job(job_routes, "j-1", ["wf-1"])
    content_t2 = b'{"message": "only-task2"}\n'
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": _FakeWorkflow("wf-1")},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_workflows._workflows["wf-1"].task_ids = ["tsk-00000000", "tsk-00000002"]
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_log_bytes={"tsk-00000002": content_t2},
    )
    monkeypatch.setattr(job_routes_module, "flowmesh_for", lambda _request: fake_fm)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-1/logs/download",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 200
    buf = io.BytesIO(resp.content)
    with tarfile.open(fileobj=buf, mode="r") as tf:
        names = tf.getnames()
        assert names == ["tsk-00000002-logs.jsonl"]


@pytest.mark.anyio
async def test_download_logs_all_archives_missing_returns_empty_tar(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_job(job_routes, "j-1", ["wf-1"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": _FakeWorkflow("wf-1")},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_workflows._workflows["wf-1"].task_ids = ["tsk-00000011", "tsk-00000012"]
    fake_fm = _FakeFlowMesh(workflows=fake_workflows, task_log_bytes={})
    monkeypatch.setattr(job_routes_module, "flowmesh_for", lambda _request: fake_fm)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-1/logs/download",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 200
    buf = io.BytesIO(resp.content)
    with tarfile.open(fileobj=buf, mode="r") as tf:
        assert tf.getmembers() == []


@pytest.mark.anyio
async def test_download_logs_ownership_check_returns_404(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_job(job_routes, "j-1", ["wf-1"])
    fake_workflows = _FakeWorkflows(
        workflows={},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_fm = _FakeFlowMesh(workflows=fake_workflows)
    monkeypatch.setattr(job_routes_module, "flowmesh_for", lambda _request: fake_fm)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-foreign/logs/download",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 404
    assert fake_fm.raw_calls == []


@pytest.mark.anyio
async def test_download_logs_api_error_returns_502(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_job(job_routes, "j-1", ["wf-1"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": _FakeWorkflow("wf-1")},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_workflows._workflows["wf-1"].task_ids = ["tsk-badbad01"]
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_log_errors={
            "tsk-badbad01": APIError(
                "upstream failure",
                status_code=500,
                method="GET",
                url="/results/tsk-badbad01/logs",
            )
        },
    )
    monkeypatch.setattr(job_routes_module, "flowmesh_for", lambda _request: fake_fm)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-1/logs/download",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 502


@pytest.mark.anyio
async def test_stream_logs_not_found_error_emits_structured_sse_error(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NotFoundError mid-stream must emit a structured JSON error frame."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": _FakeWorkflow("wf-1")},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
        stream_error=NotFoundError(
            "workflow wf-1 not found", status_code=404, method="GET", url="/logs/stream"
        ),
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _request: _FakeFlowMesh(fake_workflows),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-1/logs/stream",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 200
    raw = resp.text
    # Locate the error event block
    error_data: dict[str, Any] | None = None
    for block in raw.split("\n\n"):
        lines = block.splitlines()
        event_type = next(
            (ln[len("event:") :].strip() for ln in lines if ln.startswith("event:")),
            None,
        )
        if event_type == "error":
            data_line = next(
                (ln[len("data:") :].strip() for ln in lines if ln.startswith("data:")),
                None,
            )
            if data_line:
                error_data = json.loads(data_line)
    assert error_data is not None, "no error event frame found in SSE body"
    assert error_data["kind"] == "stream_error"
    assert error_data["code"] == "NotFoundError"
    # message must not contain raw exception repr / internal details
    assert "not found or expired" in error_data["message"]


def test_safe_tar_name_accepts_normal_ids() -> None:
    """_safe_tar_name accepts standard and uppercase task IDs."""
    assert job_routes_module._safe_tar_name("tsk-00000abc") == "tsk-00000abc-logs.jsonl"
    assert (
        job_routes_module._safe_tar_name("tsk-uppercaseXYZ")
        == "tsk-uppercaseXYZ-logs.jsonl"
    )


def test_safe_tar_name_escapes_path_separators() -> None:
    """_safe_tar_name URL-encodes path separators so distinct IDs stay distinct."""
    slash = job_routes_module._safe_tar_name("tsk-with/slash")
    assert slash == "tsk-with%2Fslash-logs.jsonl"
    # Distinct inputs must produce distinct member names (collision-free).
    underscore = job_routes_module._safe_tar_name("tsk-with_slash")
    backslash = job_routes_module._safe_tar_name("tsk-with\\slash")
    assert len({slash, underscore, backslash}) == 3


def test_safe_tar_name_preserves_whitespace_so_no_collision() -> None:
    """IDs differing only by surrounding whitespace must produce distinct names."""
    bare = job_routes_module._safe_tar_name("tsk-abc")
    padded = job_routes_module._safe_tar_name(" tsk-abc ")
    assert bare == "tsk-abc-logs.jsonl"
    assert padded == "%20tsk-abc%20-logs.jsonl"
    assert bare != padded


def test_safe_tar_name_rejects_degenerate_ids() -> None:
    """_safe_tar_name raises ValueError for IDs that resolve to parent/current/empty."""
    with pytest.raises(ValueError):
        job_routes_module._safe_tar_name("..")
    with pytest.raises(ValueError):
        job_routes_module._safe_tar_name(".")
    with pytest.raises(ValueError):
        job_routes_module._safe_tar_name("")


@pytest.mark.anyio
async def test_download_logs_invalid_task_id_skipped(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task IDs unsafe for tar members are skipped; valid uppercase IDs appear."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    content_good = b'{"message": "good-task"}\n'
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": _FakeWorkflow("wf-1")},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    # Mix: one path-traversal id (reduces to ".."), one valid id with uppercase chars
    fake_workflows._workflows["wf-1"].task_ids = [
        "..",
        "tsk-upperXYZ",
    ]
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_log_bytes={"tsk-upperXYZ": content_good},
    )
    monkeypatch.setattr(job_routes_module, "flowmesh_for", lambda _request: fake_fm)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-1/logs/download",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 200
    buf = io.BytesIO(resp.content)
    with tarfile.open(fileobj=buf, mode="r") as tf:
        names = tf.getnames()
    # Unsafe id was skipped; uppercase id is included
    assert names == ["tsk-upperXYZ-logs.jsonl"]
    # The fake was never called with the unsafe path
    called_paths = [path for _, path in fake_fm.raw_calls]
    assert not any("%2E%2E" in p or ".." in p for p in called_paths)


@pytest.mark.anyio
async def test_download_logs_spool_spills_to_disk(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Archive exceeding LUMILAKE_LOG_DOWNLOAD_SPOOL_MAX_MB must spill spool to disk."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    # Two 1 MiB members — total tar will exceed a 1 MiB spool threshold
    member_bytes = b"x" * (1024 * 1024)
    fake_workflows = _FakeWorkflows(
        workflows={"wf-1": _FakeWorkflow("wf-1")},
        logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
    )
    fake_workflows._workflows["wf-1"].task_ids = ["tsk-aa000001", "tsk-aa000002"]
    fake_fm = _FakeFlowMesh(
        workflows=fake_workflows,
        task_log_bytes={
            "tsk-aa000001": member_bytes,
            "tsk-aa000002": member_bytes,
        },
    )
    monkeypatch.setattr(job_routes_module, "flowmesh_for", lambda _request: fake_fm)
    # Set spool threshold to 1 MiB so the two-member tar spills to disk
    monkeypatch.setattr(job_routes_module.envs, "LUMILAKE_LOG_DOWNLOAD_SPOOL_MAX_MB", 1)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-1/workflows/wf-1/logs/download",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 200
    buf = io.BytesIO(resp.content)
    with tarfile.open(fileobj=buf, mode="r") as tf:
        names = sorted(tf.getnames())
    assert names == ["tsk-aa000001-logs.jsonl", "tsk-aa000002-logs.jsonl"]
    # Verify the content round-trips correctly despite spilling
    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r") as tf:
        member = tf.extractfile("tsk-aa000001-logs.jsonl")
        assert member is not None
        assert member.read() == member_bytes


@pytest.mark.anyio
async def test_a_terminal_progress_read_computes_the_usage_it_finalizes(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read before the finalizer serves the computed usage and finalizes it."""
    _seed_job(job_routes, "j-1", ["wf-1"])
    record = job_routes.jobs["j-1"]
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(
            lambda cls: _FakeProgressServer(None, {"j-1": {"wf-1": ["tsk-00000001"]}})
        ),
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for",
        lambda _r: _FakeFlowMesh(
            _FakeWorkflows(
                workflows={"wf-1": _FakeWorkflow("wf-1", "DONE", ["tsk-00000001"])},
                logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
            ),
            task_results={
                "tsk-00000001": _api_result(
                    "tsk-00000001", _api_usage(100, 50, calls=4)
                )
            },
        ),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get(
            "/jobs/j-1/progress", headers={"Authorization": "Bearer token"}
        )

    assert resp.json()["data"]["progress"]["usage"]["calls"] == 4
    assert record.terminal_usage_finalized is True


def test_a_stored_payload_with_an_unknown_status_is_refused() -> None:
    """The record's status field validates the stored value, so an unknown one
    is pydantic's refusal naming the field rather than a record with a stray
    value."""
    payload = {
        "job_id": "job-bad",
        "status": "queued",
        "submitted_at": "2026-02-20T00:00:00+00:00",
        "inputs": {},
        "output_location": {"graph": S3Location(type=LocationType.S3, prefix="x/y")},
    }
    with pytest.raises(ValueError, match="status"):
        record_from_payload(payload)


@pytest.mark.anyio
async def test_result_of_a_cancelled_job_is_refused_after_a_storage_reload(
    app: FastAPI, job_routes: Any
) -> None:
    """A record rebuilt from storage carries its enum status, so a cancelled
    job's result is a 409 rather than the live view."""
    record = JobRecord(
        job_id="j-cancelled-reload",
        status=JobStatus.CANCELLED,
        submitted_at=dt.datetime.now(dt.UTC).isoformat(),
        inputs={},
        output_location={"out": S3Location(type=LocationType.S3, prefix="x/y")},
        org_id="demo",
        user_id="alice@example.com",
        result=LumilakeResponse(outputs={}),
    )
    job_routes._job_storage.save(record)
    job_routes.jobs.clear()
    payload = job_routes._job_storage.load(record.job_id)
    payload["status"] = "cancelled"
    loaded = record_from_payload(payload)
    assert loaded.status is JobStatus.CANCELLED

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/jobs/j-cancelled-reload/result",
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 409
    assert resp.json()["detail"] == "job cancelled"
