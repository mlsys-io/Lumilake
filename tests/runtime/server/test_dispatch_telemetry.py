import asyncio
from typing import Any, cast

import pytest

from tests.support.runtime_server import (
    RecordingRuntimeManager,
    attach_request_states,
    enqueue_job,
    make_batch,
    make_workflow,
    patch_capacity,
)


@pytest.mark.asyncio
async def test_dispatch_loop_records_one_row_per_workflow(
    server_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two jobs queued behind each other each get one raw dispatch row with
    the right batch ids, and no summary or duration field is added."""
    server = server_factory()
    server.config.batch_size = 1
    server.runtime_manager = cast(Any, RecordingRuntimeManager())

    workflows = [
        make_workflow(
            workflow_id="wf-a",
            request_id="req-a",
            graph_name="ga",
            public_graph_name="shared",
        ),
        make_workflow(
            workflow_id="wf-b",
            request_id="req-b",
            graph_name="gb",
            public_graph_name="shared",
        ),
    ]
    attach_request_states(server, workflows)
    enqueued = [await enqueue_job(server, workflow) for workflow in workflows]

    async def _no_accumulation_wait(free: Any = None) -> None:
        return

    async def _fake_process_batch(
        selected_batch: Any,
        batch_id: str,
        selected_workers: list[str],
        worker_profiles: dict[str, dict[str, Any]],
        *,
        execution_request_id: str,
        member_request_ids: set[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        outputs = {
            item.workflow_id: {"output": [f"value-{item.request_id}"]}
            for item in selected_batch.workflows
        }
        return outputs, {}

    patch_capacity(server, ["cpu-0", "cpu-1"], [])
    monkeypatch.setattr(
        server, "_maybe_wait_for_batch_accumulation", _no_accumulation_wait
    )
    monkeypatch.setattr(server, "_process_batch", _fake_process_batch)

    scheduler_task = asyncio.create_task(server._scheduler_loop())
    for _ in range(200):
        if server.workflow_dispatches_for_request(
            "req-a"
        ) and server.workflow_dispatches_for_request("req-b"):
            break
        await asyncio.sleep(0)
    scheduler_task.cancel()
    try:
        await scheduler_task
    except asyncio.CancelledError:
        pass

    rows_a = server.workflow_dispatches_for_request("req-a")
    rows_b = server.workflow_dispatches_for_request("req-b")

    assert len(rows_a) == 1
    assert len(rows_b) == 1
    row_a = rows_a[0]
    row_b = rows_b[0]

    # One row per workflow, keyed to the right workflow.
    assert row_a.workflow_id == enqueued[0].workflow_id
    assert row_b.workflow_id == enqueued[1].workflow_id
    assert row_a.graph_name == "ga"
    assert row_b.graph_name == "gb"
    assert row_a.public_graph_name == "shared"

    # Each job was its own batch (batch_size=1), so each row's batch holds
    # only that workflow.
    assert row_a.batch_id != row_b.batch_id
    assert row_a.batch_workflow_ids == [enqueued[0].workflow_id]
    assert row_b.batch_workflow_ids == [enqueued[1].workflow_id]
    assert row_a.workers == ["cpu-0"]
    assert row_b.workers == ["cpu-1"]

    # enqueued_at <= dispatched_at, and dispatched_at is a raw epoch second.
    assert row_a.enqueued_at <= row_a.dispatched_at
    assert row_b.enqueued_at <= row_b.dispatched_at
    assert row_a.dispatched_at > 0

    # Raw facts only: no summary or duration field was added.
    dumped = row_a.model_dump()
    assert "duration_seconds" not in dumped
    assert "wait_seconds" not in dumped
    assert "count" not in dumped
    assert set(dumped) == {
        "workflow_id",
        "graph_name",
        "public_graph_name",
        "slice_index",
        "slice_start",
        "slice_length",
        "total_length",
        "enqueued_at",
        "dispatched_at",
        "miss_count",
        "batch_id",
        "execution_request_id",
        "batch_workflow_ids",
        "workers",
        "flowmesh_workflow_id",
        "flowmesh_workflow_ids",
    }


@pytest.mark.asyncio
async def test_failed_batch_keeps_flowmesh_workflow_ids_on_rows(
    server_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch whose ``_process_batch`` raises after the runtime manager
    recorded its FlowMesh workflow ids keeps every id on its dispatch rows, in
    dispatch order."""
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = cast(Any, runtime_manager)

    workflows = [
        make_workflow(
            workflow_id="wf-a",
            request_id="req-a",
            graph_name="ga",
            public_graph_name="shared",
        )
    ]
    attach_request_states(server, workflows)
    batch = make_batch(workflows)

    async def _raising_process_batch(
        selected_batch: Any,
        batch_id: str,
        selected_workers: list[str],
        worker_profiles: dict[str, dict[str, Any]],
        *,
        execution_request_id: str,
        member_request_ids: set[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # The runtime manager records each FM workflow id on submit, before the
        # batch later fails.
        runtime_manager._batch_workflow_id[(execution_request_id, batch_id)] = [
            "fm-failed-1",
            "fm-failed-2",
        ]
        rows = server.workflow_dispatches_for_request("req-a")
        assert [row.flowmesh_workflow_ids for row in rows] == [
            ["fm-failed-1", "fm-failed-2"]
        ]
        raise RuntimeError("boom after submit")

    monkeypatch.setattr(server, "_process_batch", _raising_process_batch)
    await server._run_batch(["worker-1"], batch)

    rows = server.workflow_dispatches_for_request("req-a")
    assert len(rows) == 1
    assert rows[0].flowmesh_workflow_ids == ["fm-failed-1", "fm-failed-2"]


@pytest.mark.asyncio
async def test_both_fill_paths_serve_the_first_id_on_the_row(
    server_factory,
) -> None:
    """The singular id follows the list whether the server fills the list by
    assignment (``_fill_flowmesh_workflow_ids``) or by ``model_copy`` (the
    dispatch snapshot for later batches)."""
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = cast(Any, runtime_manager)

    workflows = [
        make_workflow(
            workflow_id="wf-a",
            request_id="req-a",
            graph_name="ga",
            public_graph_name="shared",
        )
    ]
    attach_request_states(server, workflows)
    batch = make_batch(workflows)
    runtime_manager._batch_workflow_id[("exec-1", "batch-1")] = ["fm-1", "fm-2"]

    server._record_workflow_dispatches(
        batch,
        batch_id="batch-1",
        execution_request_id="exec-1",
        workers=["worker-1"],
    )
    (row,) = server._requests["req-a"].workflow_dispatches
    assert row.flowmesh_workflow_id is None

    server._fill_flowmesh_workflow_ids(
        batch_id="batch-1",
        execution_request_id="exec-1",
        member_request_ids={"req-a"},
    )
    assert row.flowmesh_workflow_ids == ["fm-1", "fm-2"]
    assert row.flowmesh_workflow_id == "fm-1"

    (snapshot,) = server.workflow_dispatches_for_request("req-a")
    assert snapshot.flowmesh_workflow_id == "fm-1"

    runtime_manager._batch_workflow_id[("exec-2", "batch-2")] = ["fm-3"]
    server._record_workflow_dispatches(
        batch,
        batch_id="batch-2",
        execution_request_id="exec-2",
        workers=["worker-1"],
    )
    _, later = server.workflow_dispatches_for_request("req-a")
    assert later.flowmesh_workflow_id == "fm-3"
