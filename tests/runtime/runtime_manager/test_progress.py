from unittest.mock import patch

import pytest

from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.schemas.progress import BatchNodeStats


@pytest.mark.parametrize(
    ("request_id", "batch_id", "total_nodes", "start_t", "end_t", "final_t", "done"),
    [
        ("req-1", "batch-1", 4, 100.0, 130.0, 3000.0, True),
        ("req-2", "batch-2", 2, 200.0, None, 260.0, False),
    ],
)
def test_batch_progress_elapsed_and_node_totals(
    request_id: str,
    batch_id: str,
    total_nodes: int,
    start_t: float,
    end_t: float | None,
    final_t: float,
    done: bool,
    flowmesh_manager: FlowmeshRuntimeManager,
) -> None:
    with patch(
        "lumilake_server.runtime.runtime_manager.time.time",
        return_value=start_t,
    ):
        flowmesh_manager.mark_batch_pending(
            request_id,
            batch_id,
            total_nodes=total_nodes,
            output_nodes=1,
        )
        flowmesh_manager.mark_batch_running(request_id, batch_id)
    if end_t is not None:
        with patch(
            "lumilake_server.runtime.runtime_manager.time.time",
            return_value=end_t,
        ):
            flowmesh_manager.mark_batch_completed(request_id, batch_id)
    with patch(
        "lumilake_server.runtime.runtime_manager.time.time",
        return_value=final_t,
    ):
        progress = flowmesh_manager._build_batch_progress([(request_id, batch_id)])

    assert progress.overall_progress.raw_nodes == total_nodes
    assert progress.overall_progress.flowmesh_nodes == total_nodes
    batch_info = progress.batches[0]
    if done:
        assert progress.completed == 1
        assert progress.running == 0
        assert batch_info.status == "COMPLETED"
    else:
        assert progress.completed == 0
        assert progress.running == 1
        assert batch_info.status == "RUNNING"
    expected_elapsed = 30.0 if done else 60.0
    assert batch_info.elapsed_time == expected_elapsed


def test_batch_progress_counts_flowmesh_task_status_values(
    flowmesh_manager: FlowmeshRuntimeManager,
) -> None:
    request_id = "req-3"
    batch_id = "batch-3"
    batch_key = (request_id, batch_id)
    flowmesh_manager.mark_batch_pending(
        request_id, batch_id, total_nodes=4, output_nodes=1
    )
    flowmesh_manager.mark_batch_running(request_id, batch_id)
    flowmesh_manager._execution_task_status[batch_key] = {
        "t1": "PENDING",
        "t2": "DISPATCHED",
        "t3": "DONE",
        "t4": "FAILED",
    }

    progress = flowmesh_manager._build_batch_progress([batch_key])
    nodes = progress.batches[0].nodes
    assert nodes == BatchNodeStats(
        total=4, succeeded=1, failed=1, dispatched=1, pending=1
    )


def test_batch_progress_counts_multiple_running_batches(
    flowmesh_manager: FlowmeshRuntimeManager,
) -> None:
    request_id = "req-4"
    first_batch = "batch-1"
    second_batch = "batch-2"
    first_key = (request_id, first_batch)
    second_key = (request_id, second_batch)
    flowmesh_manager.mark_batch_pending(
        request_id, first_batch, total_nodes=2, output_nodes=1
    )
    flowmesh_manager.mark_batch_pending(
        request_id, second_batch, total_nodes=3, output_nodes=1
    )
    flowmesh_manager.mark_batch_running(request_id, first_batch)
    flowmesh_manager.mark_batch_running(request_id, second_batch)
    flowmesh_manager._execution_task_status[first_key] = {
        "a": "DISPATCHED",
        "b": "PENDING",
    }
    flowmesh_manager._execution_task_status[second_key] = {
        "c": "DONE",
        "d": "FAILED",
        "e": "PENDING",
    }

    progress = flowmesh_manager._build_batch_progress([first_key, second_key])

    assert progress.running == 2
    statuses = [item.status for item in progress.batches]
    assert statuses == ["RUNNING", "RUNNING"]
    batch_ids = [item.batch_id for item in progress.batches]
    assert batch_ids == [first_batch, second_batch]
