"""Regression: ``_run_job`` finalization must not overwrite a status the
``cancel_job`` endpoint set during the unlocked artifact-storage gap.

Race window: ``_run_job`` releases ``jobs_lock`` to call ``_store_artifacts``
(I/O), and ``cancel_job`` can flip ``record.status = "cancelled"`` during
that gap. The finalize block re-acquires the lock and must re-check status
before committing ``completed``/``failed`` and ``finished_at``.
"""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from lumid_hooks import PrincipalContext

import lumilake_server.routes.jobs as job_routes_module
from lumilake_server.records import TERMINAL_JOB_STATUSES, JobRecord
from lumilake_server.routes.jobs import _run_job
from lumilake_server.runtime.protocol import Priority
from lumilake_server.schemas.dispatch import WorkflowDispatch
from lumilake_server.schemas.io import S3Location


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _make_record(job_id: str) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        status="running",
        submitted_at="2026-01-01T00:00:00+00:00",
        started_at="2026-01-01T00:00:00+00:00",
        finished_at=None,
        inputs={},
        output_location={"g": S3Location(type="s3", prefix="out/")},
    )


def _dispatch_row() -> WorkflowDispatch:
    """One real row carrying a FlowMesh workflow id."""
    return WorkflowDispatch(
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
        flowmesh_workflow_id="fm-1",
    )


class _StubServer:
    """Server stub: ``execute`` either raises ``error`` or returns an empty result."""

    runtime_manager: Any = type(
        "_RM",
        (),
        {
            "set_dispatch_token": staticmethod(lambda *a, **kw: None),
            "set_api_credential": staticmethod(lambda *a, **kw: None),
        },
    )()

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def parse_query(self, graph_specs: Any) -> Any:
        return graph_specs

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        if self.error is not None:
            raise self.error
        return _StubResponse()

    def trace_ids_for_request(self, *_a: Any) -> list[str]:
        return []

    def task_ids_for_request(self, *_a: Any) -> dict[str, list[str]]:
        return {"wf-1": ["tsk-1"]}

    def workflow_dispatches_for_request(self, *_a: Any) -> list[WorkflowDispatch]:
        # A fresh row per call, so a saved row is a snapshot, not a later mutation.
        return [_dispatch_row()]

    def optimization_seconds_for_request(self, *_a: Any) -> float:
        return 0.0

    def selection_seconds_for_request(self, *_a: Any) -> float:
        return 0.0

    def clustering_seconds_for_request(self, *_a: Any) -> float:
        return 0.0

    def release_request_workflows(self, *_a: Any) -> None:
        return None


class _StubResponse:
    def model_dump(self) -> dict[str, Any]:
        return {"outputs": {}, "error_info": None}


@pytest.mark.anyio
async def test_finalize_skips_overwrite_when_cancel_won_during_unlocked_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation flipped during the artifact-storage gap must survive.

    Drives ``_run_job`` with a fake server whose ``execute`` returns a normal
    response. The mocked ``_store_artifacts`` (which runs OUTSIDE the lock)
    flips ``record.status`` to ``"cancelled"`` mid-call — simulating a
    concurrent ``cancel_job`` HTTP request. After ``_run_job`` returns, the
    record must still read ``cancelled`` (not ``completed``) and
    ``finished_at`` must keep the cancel-set value.
    """
    record = _make_record("job-cancel-race")

    cancel_finished_at = "2026-06-12T12:00:00+00:00"

    def _fake_store_artifacts(_job_id: str, payload: Any) -> Any:
        # Simulate the cancel_job HTTP handler firing during the unlocked
        # I/O window: flip status + finished_at as cancel_job would.
        record.status = "cancelled"
        record.error = "cancelled by user"
        record.finished_at = cancel_finished_at
        return payload

    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _StubServer()),
    )
    monkeypatch.setattr(
        job_routes_module, "build_request_data_profile_tasks", lambda **_: []
    )
    monkeypatch.setattr(job_routes_module, "_store_artifacts", _fake_store_artifacts)
    monkeypatch.setattr(
        job_routes_module._job_storage, "save", lambda _r: None, raising=False
    )
    monkeypatch.setattr(
        job_routes_module, "_dump_output_locations", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(job_routes_module, "emit_usage", AsyncMock(return_value=None))
    monkeypatch.setattr(
        job_routes_module, "register_resource", AsyncMock(return_value=None)
    )

    principal = PrincipalContext(
        principal_id="p1",
        external_id="u1",
        org_id="o1",
        principal_type="user",
        scopes=["admin"],
    )

    with patch.object(job_routes_module, "LumilakeResponse") as fake_response_cls:
        fake_validated = type(
            "_V",
            (),
            {
                "error_info": None,
                "outputs": {},
                "model_validate": classmethod(lambda cls, v: fake_validated),
            },
        )
        fake_response_cls.model_validate = lambda v: fake_validated
        await _run_job(
            job_id=record.job_id,
            graph_specs={},
            workflow_slices={},
            record=record,
            priority=Priority.MEDIUM,
            principal=principal,
            runtime_token=None,
            trace_id=record.job_id,
            optimizer_type="halo",
        )

    assert record.status == "cancelled", (
        f"finalize overwrote cancellation: status={record.status!r} — the "
        "race-recheck guard at routes/jobs.py around the post-execute lock "
        "is missing or wrong"
    )
    assert (
        record.finished_at == cancel_finished_at
    ), "finalize overwrote cancel-set finished_at"
    assert record.error == "cancelled by user"


@pytest.mark.anyio
async def test_run_job_prestart_cancel_persists_zero_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job cancelled before its runner starts must persist an all-zero
    ``WorkflowUsage`` (not null) so ``GET /jobs/{id}/progress`` reports zero
    model calls rather than unavailable usage."""
    record = _make_record("job-prestart-cancel")
    record.status = "cancelled"
    record.finished_at = "2026-06-12T12:00:00+00:00"

    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(
            lambda cls: _StubServer(error=AssertionError("execute must not run"))
        ),
    )
    monkeypatch.setattr(
        job_routes_module, "build_request_data_profile_tasks", lambda **_: []
    )
    monkeypatch.setattr(
        job_routes_module._job_storage, "save", lambda _r: None, raising=False
    )
    monkeypatch.setattr(
        job_routes_module, "_dump_output_locations", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(job_routes_module, "emit_usage", AsyncMock(return_value=None))
    monkeypatch.setattr(
        job_routes_module, "register_resource", AsyncMock(return_value=None)
    )

    # The pre-start branch must reach _persist_terminal_usage, which reads
    # the job's (empty) workflow ids and sums to an all-zero WorkflowUsage.
    class _ZeroWorkflows:
        async def retrieve(self, workflow_id: str) -> Any:
            raise AssertionError("no workflows on a pre-cancelled job")

    class _ZeroFm:
        workflows = _ZeroWorkflows()

    monkeypatch.setattr(
        job_routes_module, "flowmesh_for_token", lambda _token: _ZeroFm()
    )

    principal = PrincipalContext(
        principal_id="p1",
        external_id="u1",
        org_id="o1",
        principal_type="user",
        scopes=["admin"],
    )

    await _run_job(
        job_id=record.job_id,
        graph_specs={},
        workflow_slices={},
        record=record,
        priority=Priority.MEDIUM,
        principal=principal,
        runtime_token=None,
        trace_id=record.job_id,
        optimizer_type="halo",
    )

    assert record.status == "cancelled"
    assert record.progress.usage is not None
    assert record.progress.usage.model_dump() == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "calls": 0,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 0.0,
    }


@pytest.mark.anyio
@pytest.mark.parametrize("error", [None, RuntimeError("boom")], ids=["run", "raise"])
async def test_terminal_save_already_carries_dispatch_rows_and_ids(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> None:
    """No save with a terminal status leaves out the dispatch rows or the
    job's task ids, and each saved row keeps its FlowMesh workflow id."""
    record = _make_record("job-terminal-rows")
    saved: list[tuple[str, list[str], dict[str, list[str]]]] = []

    def _capture_save(saved_record: JobRecord) -> None:
        saved.append(
            (
                saved_record.status,
                [
                    row.flowmesh_workflow_id or ""
                    for row in saved_record.workflow_dispatches
                ],
                saved_record.job_task_ids.copy(),
            )
        )

    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _StubServer(error=error)),
    )
    monkeypatch.setattr(
        job_routes_module._job_storage, "save", _capture_save, raising=False
    )
    monkeypatch.setattr(
        job_routes_module, "_persist_terminal_usage", AsyncMock(return_value=None)
    )

    await _run_job(
        job_id=record.job_id,
        graph_specs={},
        workflow_slices={},
        record=record,
        priority=Priority.MEDIUM,
        principal=PrincipalContext(
            principal_id="p1",
            external_id="u1",
            org_id="o1",
            principal_type="user",
            scopes=["admin"],
        ),
        runtime_token=None,
        trace_id=record.job_id,
        optimizer_type="halo",
        suppress_hooks=True,
    )

    terminal_saves = [item for item in saved if item[0] in TERMINAL_JOB_STATUSES]
    assert terminal_saves
    for status, flowmesh_ids, task_ids in terminal_saves:
        assert flowmesh_ids == ["fm-1"], status
        assert task_ids == {"wf-1": ["tsk-1"]}, status


def _smoke() -> None:
    # Make the module importable in environments without pytest-anyio.
    asyncio.run(asyncio.sleep(0))
