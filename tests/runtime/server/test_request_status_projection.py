from typing import Any, cast

import pytest

from lumilake_server.runtime.protocol import LumilakeRequestConfig
from lumilake_server.runtime.request import RequestHandler
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.runtime.server import RequestState
from lumilake_server.schemas.progress import (
    BatchNodeStats,
    BatchProgress,
    BatchProgressEntry,
    BatchStatus,
    JobProgress,
    OverallProgress,
    ProgressDetails,
    ProgressStep,
    RuntimeStatus,
)
from tests.support.runtime_server import FakeHandler, RecordingRuntimeManager


def _status(
    *,
    succeeded: int = 0,
    pending: int = 0,
    completed: bool = False,
    batches: list[BatchProgressEntry] | None = None,
    batch_completed: int = 0,
    batch_running: int = 0,
    eta_seconds: float | None = None,
) -> RuntimeStatus:
    entries = batches or []
    return RuntimeStatus(
        execution=ProgressStep(
            completed=completed,
            details=ProgressDetails(succeeded=succeeded, pending=pending),
        ),
        batch_progress=BatchProgress(
            total=len(entries),
            completed=batch_completed,
            running=batch_running,
            batches=entries,
            overall_progress=OverallProgress(
                total_nodes=sum(batch.nodes.total for batch in entries),
                completed_nodes=sum(batch.nodes.succeeded for batch in entries),
            ),
            eta_seconds=eta_seconds,
        ),
    )


def _batch(
    batch_id: str, status: BatchStatus, succeeded: int, pending: int, total: int
) -> BatchProgressEntry:
    return BatchProgressEntry(
        batch_id=batch_id,
        status=status,
        nodes=BatchNodeStats(succeeded=succeeded, pending=pending, total=total),
    )


@pytest.mark.asyncio
async def test_get_request_status_mirrors_shared_execution_progress(
    server_factory,
) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager(
        status_by_request={
            "exec-1": _status(
                succeeded=1,
                pending=2,
                batches=[_batch("batch-1", BatchStatus.RUNNING, 1, 2, 3)],
                batch_running=1,
                eta_seconds=10.0,
            )
        }
    )
    server.runtime_manager = cast(Any, runtime_manager)

    server._progress["req-a"] = JobProgress()
    server._progress["req-b"] = JobProgress()
    server._request_execution_ids["req-a"] = {"exec-1"}
    server._request_execution_ids["req-b"] = {"exec-1"}

    status_a = await server.get_request_status("req-a")
    status_b = await server.get_request_status("req-b")

    assert status_a is not None
    assert status_b is not None
    assert status_a.execution is not None
    assert status_b.execution is not None
    assert status_a.execution.details.succeeded == 1
    assert status_b.execution.details.pending == 2
    assert status_a.batch_progress.running == 1
    assert status_b.batch_progress.overall_progress.total_nodes == 3


@pytest.mark.parametrize(("done", "pending", "expected"), [(3, 0, 100.0), (1, 3, 50.0)])
@pytest.mark.asyncio
async def test_get_request_status_runtime_percentage_is_capped(
    server_factory, done, pending, expected
) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager(
        status_by_request={
            "exec-1": _status(
                succeeded=done,
                pending=pending,
                batches=[
                    _batch(
                        "batch-1", BatchStatus.RUNNING, done, pending, done + pending
                    )
                ],
                batch_running=1,
            )
        }
    )
    server.runtime_manager = cast(Any, runtime_manager)
    server._progress["req-a"] = JobProgress()
    server._request_execution_ids["req-a"] = {"exec-1"}
    server._requests["req-a"] = RequestState(
        handler=cast(RequestHandler, FakeHandler()),
        config=LumilakeRequestConfig(user_id="req-a", principal_id="req-a"),
        pending_workflows=set(),
        workflow_lengths={},
        pending_runtime_nodes_raw=0,
        processing_runtime_nodes_optimized=2,
        processed_runtime_nodes_optimized=0,
        ready=True,
    )

    status = await server.get_request_status("req-a")

    assert status is not None
    overall = status.batch_progress.overall_progress
    assert overall.total_nodes_runtime == 2
    assert overall.completed_nodes == done
    assert overall.percentage == expected


def _seed_manager(m: FlowmeshRuntimeManager, exec_id: str, statuses, chain=None):
    key = (exec_id, "b")
    m._execution_output_tasks[key] = set(statuses)
    m._execution_task_status[key] = dict(statuses)
    m._execution_workflow_id[key] = "wf"
    m._active_execution_loops.add(key)
    m._batch_status[key] = BatchStatus.RUNNING
    if chain:
        m._chain_map[key] = chain
        m._task_node_map[key] = dict.fromkeys(chain.values(), "B")


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.asyncio
async def test_get_request_status_counts_all_job_executions(server_factory, fused):
    server = server_factory()
    m = FlowmeshRuntimeManager()
    _seed_manager(m, "exec-1", {"t": "DONE"}, {"A": "B"} if fused else None)
    _seed_manager(m, "exec-2", {"p1": "PENDING", "p2": "PENDING"})
    server.runtime_manager = cast(Any, m)
    server._progress["req-a"] = JobProgress()
    server._request_execution_ids["req-a"] = {"exec-1", "exec-2"}
    server._requests["req-a"] = RequestState(
        handler=cast(RequestHandler, FakeHandler()),
        config=LumilakeRequestConfig(user_id="req-a", principal_id="req-a"),
        pending_workflows=set(),
        workflow_lengths={},
        pending_runtime_nodes_raw=0,
        processing_runtime_nodes_optimized=2,
        processed_runtime_nodes_optimized=0,
        ready=True,
    )
    status = await server.get_request_status("req-a")
    assert status is not None
    o = status.batch_progress.overall_progress
    assert (o.physical_total_nodes, o.physical_completed_nodes, o.percentage) == (
        3,
        1,
        pytest.approx(100 / 3) if fused else 50.0,
    )


@pytest.mark.asyncio
async def test_get_request_status_projects_input_completion(server_factory) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager(
        status_by_request={
            "exec-1": _status(
                batches=[_batch("batch-1", BatchStatus.COMPLETED, 2, 0, 2)],
                batch_completed=1,
                batch_running=1,
                eta_seconds=10.0,
            )
        }
    )
    server.runtime_manager = cast(Any, runtime_manager)
    server._progress["req-a"] = JobProgress()
    server._request_execution_ids["req-a"] = {"exec-1"}
    server._requests["req-a"] = RequestState(
        handler=cast(RequestHandler, FakeHandler()),
        config=LumilakeRequestConfig(user_id="req-a", principal_id="req-a"),
        pending_workflows=set(),
        workflow_lengths={"workflow-a": 4, "workflow-b": 6},
        total_input_items=10,
        completed_input_items_success=4,
        pending_runtime_nodes_raw=0,
        ready=True,
    )

    status = await server.get_request_status("req-a")

    assert status is not None
    overall = status.batch_progress.overall_progress
    assert overall.total_inputs == 10
    assert overall.completed_inputs == 4


@pytest.mark.asyncio
async def test_get_request_status_keeps_completed_batches_with_running_batch(
    server_factory,
) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager(
        status_by_request={
            "exec-old": _status(
                succeeded=2,
                completed=True,
                batches=[_batch("batch-old", BatchStatus.COMPLETED, 2, 0, 2)],
                batch_completed=1,
            ),
            "exec-new": _status(
                succeeded=1,
                pending=1,
                batches=[_batch("batch-new", BatchStatus.RUNNING, 1, 1, 2)],
                batch_running=1,
                eta_seconds=12.0,
            ),
        }
    )
    server.runtime_manager = cast(Any, runtime_manager)
    server._progress["req-a"] = JobProgress()
    server._request_execution_ids["req-a"] = {"exec-new"}
    server._request_execution_history_ids["req-a"] = {"exec-old", "exec-new"}

    status = await server.get_request_status("req-a")

    assert status is not None
    assert status.batch_progress.completed == 1
    assert status.batch_progress.running == 1
    batch_ids = [batch.batch_id for batch in status.batch_progress.batches]
    assert batch_ids == ["batch-new", "batch-old"]


def test_apply_status_keeps_a_step_the_status_omits() -> None:
    progress = JobProgress.model_validate(
        {
            "data probing": {"completed": True},
            "execution": {"completed": True},
            "outputs": {"completed": True},
            "batch_progress": {"total": 1, "completed": 1},
        }
    )

    progress.apply_status(RuntimeStatus(execution=ProgressStep(completed=False)))

    assert progress.data_probing.completed is True
    assert progress.execution.completed is False
    assert progress.outputs.completed is True
    assert progress.batch_progress.total == 1
