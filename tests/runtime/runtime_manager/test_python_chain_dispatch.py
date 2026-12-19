import json
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lumilake_server.runtime import runtime_manager
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.runtime.runtime_manager.conftest import python_result, serve
from tests.support.data_specs import python_op

SCHEDULE = Schedule(worker_assignment={"worker-1": ["A", "B", "C"]})
GRAPH_NODE_OF_TASK = {"t-chain": "B", "t-c": "C", "t-a": "A", "t-b": "B"}
WORKERS = ["worker-1"]
EMPTY_GRAPH = RuntimeGraph(nodes={}, node_order=[])
CHAIN_MEMBER_FAILED = "python task failed: chain member B failed: ValueError: boom"
DONE = "DONE"


@dataclass(frozen=True)
class ChainOutcome:
    """The task states a chain dispatch ends in, and what the poll loop sees."""

    statuses: dict[str, str]
    errors: dict[str, str | None]
    last_errors: dict[str, str | None] | None = None
    outputs: dict[str, str] | None = None


CANCELLED_WITHOUT_REASON = ChainOutcome(
    statuses={"t-chain": "CANCELLED", "t-c": DONE},
    errors={"t-chain": None},
    last_errors={"t-chain": "old"},
)


def build_request(fuse=True, outputs=None):
    graph = RuntimeGraph(
        nodes={"A": python_op("A"), "B": python_op("B", "A"), "C": python_op("C")},
        node_order=["A", "B", "C"],
        output_node_map=outputs or {"B": "b", "C": "c"},
    )
    request = RequestInfo("req-fuse", {"g": graph}, {})
    request.member_request_ids = {"req-1", "req-2"}
    request.fuse_python_steps = fuse
    request.task_owner_members = {"A": {"req-1"}, "B": {"req-2"}, "C": {"req-2"}}
    request.batch_id = "batch-1"
    request.runtime_graph = graph
    request.data_profile_graph = EMPTY_GRAPH
    return request


def install_flowmesh(
    monkeypatch, statuses, errors=None, last_errors=None, on_poll=None
):
    tasks = [SimpleNamespace(task_id=task_id) for task_id in statuses]
    submit = AsyncMock(return_value=SimpleNamespace(tasks=tasks, workflow_id="wf-1"))
    retrieve = AsyncMock(return_value=python_result({"items": []}))
    flowmesh = SimpleNamespace(
        workflows=SimpleNamespace(submit=submit, cancel=AsyncMock()),
        results=SimpleNamespace(retrieve=retrieve),
    )
    monkeypatch.setattr(
        FlowmeshRuntimeManager, "fm", property(lambda manager: flowmesh)
    )
    monkeypatch.setattr(runtime_manager, "flowmesh_for_server", lambda: flowmesh)
    nodes = {task_id: GRAPH_NODE_OF_TASK[task_id] for task_id in statuses}
    serve(monkeypatch, statuses, nodes, errors, on_poll, last_errors)
    return submit


def batch_progress(status):
    assert status is not None
    assert status.batch_progress is not None
    return status.batch_progress


def chain_progress(status):
    progress = batch_progress(status)
    return [
        (chain.members, chain.status, chain.member_reached) for chain in progress.chains
    ]


def node_counts(status):
    overall = batch_progress(status).overall_progress
    return overall.physical_total_nodes, overall.physical_completed_nodes


async def cancel_on_first_poll(manager, workflow_id):
    if not manager._cancelled_requests:
        await manager.cancel_request("req-fuse")
        manager.fm.workflows.cancel.assert_awaited_once_with(workflow_id)


@pytest.mark.asyncio
async def test_fused_dispatch_runs_one_chain_task_and_maps_it_back(
    monkeypatch, flowmesh_manager, job_storage
) -> None:
    statuses = {"t-chain": DONE, "t-c": DONE}
    submit = install_flowmesh(monkeypatch, statuses)
    await flowmesh_manager.process_request(build_request(), SCHEDULE, WORKERS)
    status = await flowmesh_manager.get_request_status("req-fuse")
    assert node_counts(status) == (2, 2)
    assert "timeoutSeconds: 1200" in submit.call_args.args[0]
    chain_map = job_storage.get_artifact(
        "req-fuse", "runtime/batch-1/python-chain-map.json"
    )
    assert json.loads(chain_map[0]) == {"A": "B"}
    task_ids = flowmesh_manager._request_task_ids
    assert task_ids[("req-1", "wf-1")] == ["t-chain"]
    assert sorted(task_ids[("req-2", "wf-1")]) == ["t-c", "t-chain"]
    assert chain_progress(status) == [(["A", "B"], DONE, "B")]


@pytest.mark.asyncio
async def test_unfused_dispatch_runs_each_step_and_reports_no_chain(
    monkeypatch, flowmesh_manager
) -> None:
    statuses = {"t-a": DONE, "t-b": DONE, "t-c": DONE}
    submit = install_flowmesh(monkeypatch, statuses)
    request = build_request(fuse=False)
    await flowmesh_manager.process_request(request, SCHEDULE, WORKERS)
    status = await flowmesh_manager.get_request_status("req-fuse")
    assert node_counts(status) == (3, 3)
    assert submit.call_args.args[0].count("taskType: python") == 3
    task_ids = flowmesh_manager._request_task_ids
    assert task_ids[("req-2", "wf-1")] == ["t-b", "t-c"]
    assert chain_progress(status) == []


@pytest.mark.asyncio
async def test_a_failed_chain_member_fails_the_request_and_names_the_member(
    monkeypatch,
) -> None:
    manager = FlowmeshRuntimeManager()
    install_flowmesh(
        monkeypatch,
        {"t-chain": "FAILED", "t-c": DONE},
        errors={"t-chain": CHAIN_MEMBER_FAILED},
    )
    with pytest.raises(RuntimeError) as raised:
        await manager.process_request(build_request(), SCHEDULE, WORKERS)
    assert "chain member B failed" in str(raised.value)
    status = await manager.get_request_status("req-fuse")
    assert chain_progress(status) == [(["A", "B"], "FAILED", "B")]
    assert not manager._cancelled_requests
    manager._execution_task_errors["t-chain"] = (
        "python task failed: RuntimeError: chain member A failed"
    )
    assert manager._chain_failed_member("t-chain", ["A", "B"]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outputs",
    [
        pytest.param(None, id="both-steps-are-outputs"),
        pytest.param({"C": "c"}, id="only-c-is-an-output"),
    ],
)
async def test_a_cancelled_chain_with_no_reason_fails_naming_the_task_and_node(
    monkeypatch, outputs
) -> None:
    outcome = CANCELLED_WITHOUT_REASON
    manager = FlowmeshRuntimeManager()
    install_flowmesh(monkeypatch, outcome.statuses, outcome.errors, outcome.last_errors)
    with pytest.raises(RuntimeError) as raised:
        await manager.process_request(build_request(outputs=outputs), SCHEDULE, WORKERS)
    assert "t-chain" in str(raised.value)
    assert "(node B)" in str(raised.value)
    assert not manager._cancelled_requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param(
            ChainOutcome(
                {"t-chain": "CANCELLED", "t-c": DONE}, {"t-chain": "cancelled"}
            ),
            id="chain-reports-cancelled",
        ),
        pytest.param(
            ChainOutcome(
                {"t-chain": "CANCELLED", "t-c": "CANCELLED"}, {"t-c": "cancelled"}
            ),
            id="other-task-cancelled",
        ),
        pytest.param(
            ChainOutcome(
                {"t-chain": "CANCELLED", "t-c": "CANCELLING"}, {"t-c": "cancelled"}
            ),
            id="other-task-cancelling",
        ),
    ],
)
async def test_a_cancelled_chain_raises_request_cancelled(monkeypatch, outcome) -> None:
    manager = FlowmeshRuntimeManager()
    install_flowmesh(monkeypatch, outcome.statuses, outcome.errors, outcome.last_errors)
    with pytest.raises(RequestCancelledError):
        await manager.process_request(build_request(), SCHEDULE, WORKERS)
    assert not manager._cancelled_requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outputs",
    [
        pytest.param(None, id="both-steps-are-outputs"),
        pytest.param({"C": "c"}, id="only-c-is-an-output"),
    ],
)
async def test_cancelling_during_the_chain_reports_it_cancelled(
    monkeypatch, outputs
) -> None:
    outcome = CANCELLED_WITHOUT_REASON
    manager = FlowmeshRuntimeManager()
    install_flowmesh(
        monkeypatch,
        outcome.statuses,
        outcome.errors,
        outcome.last_errors,
        cancel_on_first_poll,
    )
    with pytest.raises(RequestCancelledError):
        await manager.process_request(build_request(outputs=outputs), SCHEDULE, WORKERS)
    assert manager._cancelled_requests
    status = await manager.get_request_status("req-fuse")
    assert chain_progress(status) == [(["A", "B"], "CANCELLED", None)]
    assert node_counts(status) == (2, 2)
