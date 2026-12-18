import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from lumilake_server.runtime import runtime_manager as rm
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.runtime.runtime_manager.conftest import python_result, serve
from tests.support.data_specs import python_op

SCHEDULE = Schedule(worker_assignment={"worker-1": ["A", "B", "C"]})
NODES = {"t-chain": "B", "t-c": "C", "t-a": "A", "t-b": "B"}
WORKERS = ["worker-1"]
EMPTY = RuntimeGraph(nodes={}, node_order=[])


def _info(fuse=True, outputs=None):
    graph = RuntimeGraph(
        nodes={"A": python_op("A"), "B": python_op("B", "A"), "C": python_op("C")},
        node_order=["A", "B", "C"],
        output_node_map=outputs or {"B": "b", "C": "c"},
    )
    info = RequestInfo("req-fuse", {"g": graph}, {})
    info.member_request_ids, info.fuse_python_steps = {"req-1", "req-2"}, fuse
    info.task_owner_members = {"A": {"req-1"}, "B": {"req-2"}, "C": {"req-2"}}
    info.batch_id, info.runtime_graph, info.data_profile_graph = "batch-1", graph, EMPTY
    return info


def _install(monkeypatch, statuses, errors=None, old=None, poll=None):
    tasks = [NS(task_id=t) for t in statuses]
    submit = AsyncMock(return_value=NS(tasks=tasks, workflow_id="wf-1"))
    res = AsyncMock(return_value=python_result({"items": []}))
    fm = NS(workflows=NS(submit=submit, cancel=AsyncMock()), results=NS(retrieve=res))
    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: fm))
    monkeypatch.setattr(rm, "flowmesh_for_server", lambda: fm)
    serve(monkeypatch, statuses, {k: NODES[k] for k in statuses}, errors, poll, old)
    return submit


def _stats(s):
    assert s is not None and s.batch_progress is not None
    o = s.batch_progress.overall_progress
    chains = [(c.members, c.status, c.member_reached) for c in s.batch_progress.chains]
    return chains, (o.physical_total_nodes, o.physical_completed_nodes)


@pytest.mark.asyncio
@pytest.mark.parametrize("fuse", [True, False])
async def test_dispatch_progress_owners_status_and_chain_map(
    monkeypatch, flowmesh_manager, job_storage, fuse
) -> None:
    keys = ("t-chain", "t-c") if fuse else ("t-a", "t-b", "t-c")
    submit = _install(monkeypatch, dict.fromkeys(keys, "DONE"))
    await flowmesh_manager.process_request(_info(fuse), SCHEDULE, WORKERS)
    account = flowmesh_manager._request_task_ids
    s = await flowmesh_manager.get_request_status("req-fuse")
    assert _stats(s)[1] == (len(keys), len(keys))
    if not fuse:
        assert submit.call_args.args[0].count("taskType: python") == 3
        assert account[("req-2", "wf-1")] == ["t-b", "t-c"] and _stats(s)[0] == []
        return
    assert "timeoutSeconds: 1200" in submit.call_args.args[0]
    stored = job_storage.get_artifact(
        "req-fuse", "runtime/batch-1/python-chain-map.json"
    )
    assert json.loads(stored[0]) == {"A": "B"}
    assert account[("req-1", "wf-1")] == ["t-chain"]
    assert sorted(account[("req-2", "wf-1")]) == ["t-c", "t-chain"]
    assert _stats(s)[0] == [(["A", "B"], "DONE", "B")]


@pytest.mark.asyncio
async def test_chain_failure_and_cancel_cases(monkeypatch) -> None:
    e = "python task failed: chain member B failed: ValueError: boom"
    cancelled, done = {"t-chain": "CANCELLED", "t-c": "DONE"}, "DONE"
    rc, err = RequestCancelledError, {"t-c": "cancelled"}
    cases = [
        ({"t-chain": "FAILED", "t-c": done}, {"t-chain": e}, None, False, RuntimeError),
        (cancelled, {"t-chain": None}, {"t-chain": "old"}, True, rc),
        (cancelled, {"t-chain": "cancelled"}, None, False, rc),
        (cancelled, {"t-chain": None}, {"t-chain": "old"}, False, RuntimeError),
    ]
    for tc in ("CANCELLED", "CANCELLING"):
        cases.append(({"t-chain": "CANCELLED", "t-c": tc}, err, None, False, rc))

    async def _poll(m, wf):
        if not m._cancelled_requests:
            await m.cancel_request("req-fuse")
            m.fm.workflows.cancel.assert_awaited_once_with(wf)

    out_c = {"C": "c"}
    for outputs, (statuses, errors, old, cancel, expected) in [
        *((None, c) for c in cases),
        *((out_c, cases[i]) for i in (1, 3)),
    ]:
        manager = FlowmeshRuntimeManager()
        _install(monkeypatch, statuses, errors, old, _poll if cancel else None)
        with pytest.raises(expected) as raised:
            await manager.process_request(_info(outputs=outputs), SCHEDULE, WORKERS)
        if expected is RuntimeError and "FAILED" in statuses.values():
            assert "chain member B failed" in str(raised.value)
            s = await manager.get_request_status("req-fuse")
            assert _stats(s)[0] == [(["A", "B"], "FAILED", "B")]
            manager._execution_task_errors["t-chain"] = (
                "python task failed: RuntimeError: chain member A failed"
            )
            assert manager._chain_failed_member("t-chain", ["A", "B"]) is None
        elif expected is RuntimeError:
            assert "t-chain" in str(raised.value) and "(node B)" in str(raised.value)
        assert bool(manager._cancelled_requests) == cancel
        if cancel:
            s = await manager.get_request_status("req-fuse")
            assert _stats(s) == ([(["A", "B"], "CANCELLED", None)], (2, 2))


@pytest.mark.asyncio
async def test_batch_failure_maps_to_lane_question_and_owners(
    monkeypatch, flowmesh_manager, job_storage
) -> None:
    from lumilake_server.runtime.python_batch import BatchPlan, PythonBatch

    graph = RuntimeGraph(
        nodes={"A": python_op("A"), "C": python_op("C")}, node_order=["A", "C"]
    )
    info = RequestInfo("req-batch", {"g": graph}, {})
    info.member_request_ids = {"req-1", "req-2"}
    info.task_owner_members = {"A": {"req-1"}, "C": {"req-2"}}
    info.python_batch_plan = BatchPlan((PythonBatch((("A",), ("C",))),))
    info.batch_id, info.runtime_graph, info.data_profile_graph = (
        "batch-1",
        graph,
        EMPTY,
    )
    err = "python task failed: RuntimeError: batch member C failed: ValueError: boom"
    node_names = {"t-a": "A", "t-c": "C"}
    tasks = [NS(task_id="t-a")]
    submit = AsyncMock(return_value=NS(tasks=tasks, workflow_id="wf-1"))
    fm = NS(
        workflows=NS(submit=submit, cancel=AsyncMock()),
        results=NS(retrieve=AsyncMock(return_value=python_result({"items": []}))),
    )
    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: fm))
    monkeypatch.setattr(rm, "flowmesh_for_server", lambda: fm)
    serve(monkeypatch, {"t-a": "FAILED"}, node_names, {"t-a": err})
    with pytest.raises(RuntimeError) as raised:
        await flowmesh_manager.process_request(
            info, Schedule(worker_assignment={"worker-1": ["A", "C"]}), WORKERS
        )
    text = str(raised.value)
    assert "[q1: req-2]" in text
    assert sorted(flowmesh_manager._request_task_ids[("req-2", "wf-1")]) == ["t-a"]
    stored = job_storage.get_artifact(
        "req-batch", "runtime/batch-1/python-batch-map.json"
    )
    assert json.loads(stored[0])["C"] == {
        "representative": "A",
        "lane": "q1",
        "questions": ["req-2"],
    }
