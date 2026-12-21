"""Row chat totals are added once to the job's ordinary usage."""

import datetime as dt
import logging

import pytest

from lumilake import WorkflowUsage
from lumilake_server.records import JobRecord, JobStatus
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.runtime.protocol import LumilakeRequestConfig
from lumilake_server.runtime.request import RequestHandler
from lumilake_server.runtime.server import LumilakeServer, RequestState
from lumilake_server.schemas.io import LocationType, S3Location
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.server.test_jobs_workflows_routes import (
    _api_result,
    _api_usage,
    _fake_flowmesh_client,
    _FakeLogQueryResponse,
    _FakeWorkflow,
    _FakeWorkflows,
)
from tests.support.runtime_server import make_server


def _state(prompt: int, completion: int) -> RequestState:
    return RequestState(
        handler=RequestHandler.__new__(RequestHandler),
        config=LumilakeRequestConfig(user_id="u", principal_id="u"),
        pending_workflows=set(),
        row_chat_prompt_tokens=prompt,
        row_chat_completion_tokens=completion,
    )


def _record(job_id: str, trace_ids: list[str]) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        status=JobStatus.COMPLETED,
        submitted_at=dt.datetime.now(dt.UTC).isoformat(),
        inputs={},
        output_location={"out": S3Location(type=LocationType.S3, prefix="x/y")},
        org_id="demo",
        user_id="alice@example.com",
        trace_ids=trace_ids,
    )


def test_row_chat_usage_adds_prompt_and_completion_once() -> None:
    ordinary = WorkflowUsage(
        prompt_tokens=100,
        completion_tokens=50,
        reasoning_tokens=10,
        calls=4,
        retries=2,
        truncated_calls=0,
        wall_sec=3.5,
    )
    row = WorkflowUsage(
        prompt_tokens=7,
        completion_tokens=3,
        reasoning_tokens=0,
        calls=0,
        retries=0,
        truncated_calls=0,
        wall_sec=0.0,
    )
    assert job_routes_module._add_row_chat_usage(ordinary, row) == WorkflowUsage(
        prompt_tokens=107,
        completion_tokens=53,
        reasoning_tokens=10,
        calls=4,
        retries=2,
        truncated_calls=0,
        wall_sec=3.5,
    )
    assert job_routes_module._add_row_chat_usage(ordinary, None) == ordinary
    assert job_routes_module._add_row_chat_usage(None, row) is None


@pytest.mark.asyncio
async def test_persist_terminal_usage_includes_row_chat_totals_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = InMemoryJobStorage()
    monkeypatch.setattr(job_routes_module, "_job_storage", storage)
    server = make_server()
    server._requests["j-1"] = _state(prompt=7, completion=3)
    monkeypatch.setattr(LumilakeServer, "_instance", server)
    record = _record("j-1", ["wf-1"])
    wf1 = _FakeWorkflow("wf-1", "COMPLETED", completed_tasks=["tsk-00000001"])
    fake_fm = _fake_flowmesh_client(
        _FakeWorkflows(
            workflows={"wf-1": wf1},
            logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
        ),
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
    assert record.progress.usage == WorkflowUsage(
        prompt_tokens=107,
        completion_tokens=53,
        reasoning_tokens=10,
        calls=4,
        retries=2,
        truncated_calls=0,
        wall_sec=3.5,
    )


@pytest.mark.asyncio
async def test_persist_terminal_usage_null_stays_null_with_row_chat_totals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = InMemoryJobStorage()
    monkeypatch.setattr(job_routes_module, "_job_storage", storage)
    server = make_server()
    server._requests["j-1"] = _state(prompt=7, completion=3)
    monkeypatch.setattr(LumilakeServer, "_instance", server)
    record = _record("j-1", ["wf-missing"])
    fake_fm = _fake_flowmesh_client(
        _FakeWorkflows(
            workflows={},
            logs_result=_FakeLogQueryResponse(entries=[], next_cursor=None),
        ),
    )
    await job_routes_module._persist_terminal_usage(
        record, fake_fm, logging.getLogger("test")
    )
    assert record.progress.usage is None
