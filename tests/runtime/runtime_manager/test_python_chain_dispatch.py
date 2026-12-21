import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from lumilake_server.runtime import runtime_manager
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.schemas.progress import BatchProgress, RuntimeStatus
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import python_result, serve
from tests.support.data_specs import python_op

SCHEDULE = Schedule(worker_assignment={"worker-1": ["A", "B", "C"]})
GRAPH_NODE_OF_TASK = {"t-chain": "B", "t-c": "C", "t-a": "A", "t-b": "B"}
WORKERS = ["worker-1"]
EMPTY_GRAPH = RuntimeGraph(nodes={}, node_order=[])
CHAIN_MEMBER_FAILED = "python task failed: chain member B failed: ValueError: boom"
DONE = "DONE"
PollHook = Callable[[FlowmeshRuntimeManager, str], Awaitable[None]]


@dataclass(frozen=True)
class ChainOutcome:
    """The task states a chain dispatch ends in, and what the poll loop sees."""

    statuses: dict[str, str]
    errors: dict[str, str | None]
    last_errors: dict[str, str | None] | None = None
    outputs: dict[str, str] | None = None


def build_request(
    fuse: bool = True, outputs: dict[str, str] | None = None
) -> RequestInfo:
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
    monkeypatch: pytest.MonkeyPatch,
    statuses: dict[str, str],
    errors: dict[str, str | None] | None = None,
    last_errors: dict[str, str | None] | None = None,
    on_poll: PollHook | None = None,
) -> AsyncMock:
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


def batch_progress(status: RuntimeStatus | None) -> BatchProgress:
    assert status is not None
    assert status.batch_progress is not None
    return status.batch_progress


def chain_progress(
    status: RuntimeStatus | None,
) -> list[tuple[list[str], str, str | None]]:
    progress = batch_progress(status)
    return [
        (chain.members, chain.status, chain.member_reached) for chain in progress.chains
    ]


def node_counts(status: RuntimeStatus | None) -> tuple[int, int]:
    overall = batch_progress(status).overall_progress
    return overall.physical_total_nodes, overall.physical_completed_nodes


async def cancel_on_first_poll(
    manager: FlowmeshRuntimeManager, workflow_id: str
) -> None:
    if not manager._cancelled_requests:
        await manager.cancel_request("req-fuse")
        manager.fm.workflows.cancel.assert_awaited_once_with(workflow_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("fuse", [True, False], ids=["fused", "unfused"])
async def test_fused_dispatch_runs_one_chain_task_and_maps_it_back(
    monkeypatch: pytest.MonkeyPatch,
    flowmesh_manager: FlowmeshRuntimeManager,
    job_storage: InMemoryJobStorage,
    fuse: bool,
) -> None:
    statuses = (
        {"t-chain": DONE, "t-c": DONE}
        if fuse
        else {"t-a": DONE, "t-b": DONE, "t-c": DONE}
    )
    submit = install_flowmesh(monkeypatch, statuses)
    await flowmesh_manager.process_request(build_request(fuse), SCHEDULE, WORKERS)
    status = await flowmesh_manager.get_request_status("req-fuse")
    task_ids = flowmesh_manager._request_task_ids
    if not fuse:
        assert node_counts(status) == (3, 3)
        assert submit.call_args.args[0].count("taskType: python") == 3
        assert task_ids[("req-2", "wf-1")] == ["t-b", "t-c"]
        assert chain_progress(status) == []
        return
    assert node_counts(status) == (2, 2)
    assert "timeoutSeconds: 1200" in submit.call_args.args[0]
    chain_map = job_storage.get_artifact(
        "req-fuse", "runtime/batch-1/python-chain-map.json"
    )
    assert json.loads(chain_map[0]) == {"A": "B"}
    assert task_ids[("req-1", "wf-1")] == ["t-chain"]
    assert sorted(task_ids[("req-2", "wf-1")]) == ["t-c", "t-chain"]
    assert chain_progress(status) == [(["A", "B"], DONE, "B")]


@pytest.mark.asyncio
async def test_a_failed_chain_member_fails_the_request_and_names_the_member(
    monkeypatch: pytest.MonkeyPatch,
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


_CANCELLED = {"t-chain": "CANCELLED", "t-c": DONE}


def _cancel(
    errors: dict[str, str | None],
    id: str,
    *,
    statuses: dict[str, str] | None = None,
    last_errors: dict[str, str | None] | None = None,
    outputs: dict[str, str] | None = None,
    on_poll: PollHook | None = None,
    raises: type[Exception] = RequestCancelledError,
) -> tuple[Any, ...]:
    outcome = ChainOutcome(statuses or _CANCELLED, errors, last_errors, outputs)
    return outcome, on_poll, outputs, raises, id


CANCEL_CASES = [
    _cancel({"t-chain": "cancelled"}, "chain-reports-cancelled"),
    _cancel(
        {"t-chain": None},
        "no-reason",
        last_errors={"t-chain": "old"},
        raises=RuntimeError,
    ),
    _cancel(
        {"t-chain": None},
        "no-reason-only-c-is-an-output",
        last_errors={"t-chain": "old"},
        outputs={"C": "c"},
        raises=RuntimeError,
    ),
    _cancel(
        {"t-c": "cancelled"},
        "other-task-cancelled",
        statuses={**_CANCELLED, "t-c": "CANCELLED"},
    ),
    _cancel(
        {"t-c": "cancelled"},
        "other-task-cancelling",
        statuses={**_CANCELLED, "t-c": "CANCELLING"},
    ),
    _cancel(
        {"t-chain": None},
        "cancelled-during-poll",
        last_errors={"t-chain": "old"},
        on_poll=cancel_on_first_poll,
    ),
    _cancel(
        {"t-chain": None},
        "cancelled-during-poll-only-c-is-an-output",
        last_errors={"t-chain": "old"},
        outputs={"C": "c"},
        on_poll=cancel_on_first_poll,
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome,on_poll,outputs,raises",
    [case[:4] for case in CANCEL_CASES],
    ids=[case[4] for case in CANCEL_CASES],
)
async def test_a_cancelled_chain(
    monkeypatch: pytest.MonkeyPatch,
    outcome: ChainOutcome,
    on_poll: PollHook | None,
    outputs: dict[str, str] | None,
    raises: type[Exception],
) -> None:
    manager = FlowmeshRuntimeManager()
    install_flowmesh(
        monkeypatch, outcome.statuses, outcome.errors, outcome.last_errors, on_poll
    )
    with pytest.raises(raises) as raised:
        await manager.process_request(build_request(outputs=outputs), SCHEDULE, WORKERS)
    if raises is RuntimeError:
        assert "t-chain" in str(raised.value)
        assert "(node B)" in str(raised.value)
        assert not manager._cancelled_requests
        return
    if on_poll is None:
        assert not manager._cancelled_requests
        return
    assert manager._cancelled_requests
    status = await manager.get_request_status("req-fuse")
    assert chain_progress(status) == [(["A", "B"], "CANCELLED", None)]
    assert node_counts(status) == (2, 2)
