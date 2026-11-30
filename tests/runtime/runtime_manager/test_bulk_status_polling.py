import pytest
from flowmesh.models.tasks import TaskStatusPage

from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.runtime.runtime_manager.conftest import serve


@pytest.mark.asyncio
async def test_update_task_status_polls_one_workflow_listing(
    flowmesh_manager: FlowmeshRuntimeManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A poll refreshes the batch's pending tasks from one workflow status
    listing, records a failed task's redacted error, and skips a terminal batch."""
    polled = serve(
        monkeypatch,
        {"task-0": "DONE", "task-1": "FAILED", "task-2": "PENDING"},
        errors={"task-1": "Authorization: Bearer secret"},
    )
    statuses = {"task-0": "PENDING", "task-1": "PENDING", "task-2": "PENDING"}

    assert not await flowmesh_manager.update_task_status(statuses, "wf-1")
    assert polled == ["wf-1"]
    assert statuses == {"task-0": "DONE", "task-1": "FAILED", "task-2": "PENDING"}
    assert (
        flowmesh_manager._execution_task_errors["task-1"]
        == "Authorization: Bearer ***REDACTED***"
    )

    assert await flowmesh_manager.update_task_status(
        {"task-0": "DONE", "task-1": "FAILED"}, "wf-1"
    )
    assert polled == ["wf-1"]


@pytest.mark.asyncio
async def test_a_poll_reads_each_transition_once_and_stops_its_cursor(
    flowmesh_manager: FlowmeshRuntimeManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first poll takes a snapshot and keeps the cursor the page returns;
    the next sends it, so only rows changed after it are read, and a finished
    workflow stops its cursor."""
    cursors: list[str | None] = []
    served = {"task-1": "DISPATCHED"}
    serve(monkeypatch, served, cursors=cursors)
    task_statuses = {"task-1": "PENDING"}

    assert not await flowmesh_manager.update_task_status(task_statuses, "wf-1")
    assert cursors == [None]
    assert flowmesh_manager._workflow_status_cursors == {"wf-1": "task-1"}

    served["task-1"] = "DONE"
    assert await flowmesh_manager.update_task_status(task_statuses, "wf-1")
    assert cursors == [None, "task-1"]
    assert flowmesh_manager._workflow_status_cursors == {}

    assert await flowmesh_manager.update_task_status({"task-1": "PENDING"}, "wf-1")
    assert cursors == [None, "task-1", None]


@pytest.mark.asyncio
async def test_a_poll_drains_every_page_and_relists_an_expired_cursor(
    flowmesh_manager: FlowmeshRuntimeManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A poll reads on while ``has_more``; an expired cursor relists once."""
    pages = [
        TaskStatusPage(rows=[{"task_id": "task-1", "status": s}], next_cursor=c)
        for s, c in (("DISPATCHED", "5"), ("DONE", "6"))
    ]
    pages[0].has_more = True
    cursors: list[str | None] = []
    serve(monkeypatch, {}, cursors=cursors, pages=pages)
    assert await flowmesh_manager.update_task_status({"task-1": "PENDING"}, "wf-1")
    assert cursors == [None, "5"]

    flowmesh_manager._workflow_status_cursors["wf-1"] = "3"
    serve(monkeypatch, {"task-1": "DONE"}, cursors=cursors, expired={"3"})
    assert await flowmesh_manager.update_task_status({"task-1": "PENDING"}, "wf-1")
    assert cursors[-2:] == ["3", None]


@pytest.mark.asyncio
async def test_a_progress_read_leaves_a_running_loops_batch_and_cursor_alone(
    flowmesh_manager: FlowmeshRuntimeManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A progress read neither moves the loop's cursor nor reads its feed."""
    cursors: list[str | None] = []
    serve(monkeypatch, {"task-1": "DISPATCHED"}, cursors=cursors)
    flowmesh_manager._workflow_status_cursors["wf-1"] = "1:2"

    batch_key = ("req-1", "batch-1")
    loop_status = {"task-1": "PENDING", "task-2": "PENDING"}
    statuses_by_batch = {batch_key: loop_status}

    assert not await flowmesh_manager._update_batch_task_statuses(
        statuses_by_batch, [batch_key], {batch_key: "wf-1"}
    )
    assert flowmesh_manager._workflow_status_cursors == {"wf-1": "1:2"}

    flowmesh_manager._active_execution_loops.add(batch_key)
    assert not await flowmesh_manager._update_batch_task_statuses(
        statuses_by_batch, [batch_key], {batch_key: "wf-1"}
    )

    assert cursors == [None]
    assert loop_status == {"task-1": "DISPATCHED", "task-2": "PENDING"}


@pytest.mark.asyncio
async def test_a_reusing_batch_never_reads_another_submits_feed(
    flowmesh_manager: FlowmeshRuntimeManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch that submitted its unversioned reads first reads its graph's tasks
    from the graph's workflow, and its data-profile tasks from their own
    statuses, never from a workflow it did not submit them in."""
    polled = serve(
        monkeypatch,
        {},
        by_workflow={
            "wf-reads": {"task-probe": "DONE"},
            "wf-graph": {"task-graph": "DONE"},
        },
    )
    batch_key = ("req-1", "batch-1")
    flowmesh_manager._batch_workflow_id[batch_key] = ["wf-reads", "wf-graph"]
    flowmesh_manager._execution_workflow_id[batch_key] = "wf-graph"
    flowmesh_manager._execution_task_status[batch_key] = {"task-graph": "PENDING"}
    flowmesh_manager._execution_output_tasks[batch_key] = {"task-graph"}
    flowmesh_manager._data_profile_task_status[batch_key] = {"task-probe": "PENDING"}

    reported = await flowmesh_manager.get_request_status("req-1")

    assert polled == ["wf-graph"]
    assert not reported["data probing"]["completed"]
    assert reported["execution"]["completed"]
    assert flowmesh_manager._execution_task_status[batch_key] == {"task-graph": "DONE"}
