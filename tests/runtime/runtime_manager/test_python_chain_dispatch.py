import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import lumilake_server.runtime.runtime_manager as rm
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.runtime.runtime_manager.conftest import python_result, serve
from tests.support.data_specs import python_op

SCHEDULE = Schedule(worker_assignment={"worker-1": ["A", "B", "C"]})
EMPTY = RuntimeGraph(nodes={}, node_order=[], output_node_map={}, dsl_to_runtime={})
NODES = {"t-chain": "B", "t-c": "C", "t-a": "A", "t-b": "B"}
WORKERS = ["worker-1"]


def _info(fuse=True, outputs=None):
    graph = RuntimeGraph(
        nodes={"A": python_op("A"), "B": python_op("B", "A"), "C": python_op("C")},
        node_order=["A", "B", "C"],
        output_node_map=outputs or {"B": "b", "C": "c"},
        dsl_to_runtime={},
    )
    info = RequestInfo(
        request_id="req-fuse",
        runtime_graphs={"g": graph},
        data_profile_graphs={},
        member_request_ids={"req-1", "req-2"},
        task_owner_members={"A": {"req-1"}, "B": {"req-2"}, "C": {"req-2"}},
        fuse_python_steps=fuse,
    )
    info.batch_id, info.runtime_graph, info.data_profile_graph = "batch-1", graph, EMPTY
    return info


def _install(monkeypatch, statuses, errors=None, cancel=False, last_errors=None):
    manager = FlowmeshRuntimeManager()
    tasks = [NS(task_id=t) for t in statuses]
    submit = AsyncMock(return_value=NS(tasks=tasks, workflow_id="wf-1"))
    fm = NS(
        workflows=NS(submit=submit, cancel=AsyncMock()),
        results=NS(retrieve=AsyncMock(return_value=python_result({"items": []}))),
    )
    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: fm))
    monkeypatch.setattr(rm, "flowmesh_for_server", lambda: fm)
    serve(monkeypatch, statuses, {k: NODES[k] for k in statuses}, errors, last_errors)
    if cancel:
        orig = FlowmeshRuntimeManager.fetch_workflow_task_statuses

        async def _poll(self, wf, fields=None, cursor=None):
            if fields is None and not manager._cancelled_requests:
                await manager.cancel_request("req-fuse")
            return await orig(self, wf, fields=fields, cursor=cursor)

        monkeypatch.setattr(
            FlowmeshRuntimeManager, "fetch_workflow_task_statuses", _poll
        )
    return manager, submit


def _chains(s):
    return [(c.members, c.status, c.member_reached) for c in s.batch_progress.chains]


@pytest.mark.asyncio
async def test_fused_dispatch_progress_owners_status_and_chain_map(
    monkeypatch: pytest.MonkeyPatch, job_storage
) -> None:
    manager, submit = _install(monkeypatch, {"t-chain": "DONE", "t-c": "DONE"})
    await manager.process_request(_info(), SCHEDULE, WORKERS)
    assert "timeoutSeconds: 1200" in submit.call_args.args[0]
    uri = "runtime/batch-1/python-chain-map.json"
    assert json.loads(job_storage.get_artifact("req-fuse", uri)[0]) == {"A": "B"}
    assert manager._request_task_ids[("req-1", "wf-1")] == ["t-chain"]
    assert sorted(manager._request_task_ids[("req-2", "wf-1")]) == ["t-c", "t-chain"]
    s = await manager.get_request_status("req-fuse")
    o = s.batch_progress.overall_progress
    assert (o.physical_total_nodes, o.physical_completed_nodes) == (2, 2)
    assert _chains(s) == [(["A", "B"], "DONE", "B")]


@pytest.mark.asyncio
async def test_failed_and_cancelled_chains_report_grouped_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, _ = _install(monkeypatch, {"t-chain": "FAILED", "t-c": "DONE"})
    manager._execution_task_errors["t-chain"] = (
        "python task failed: chain member B failed: ValueError: boom;"
        " chain member A failed"
    )
    with pytest.raises(RuntimeError, match="chain member B failed"):
        await manager.process_request(_info(), SCHEDULE, WORKERS)
    s = await manager.get_request_status("req-fuse")
    assert _chains(s) == [(["A", "B"], "FAILED", "B")]
    manager._execution_task_errors["t-chain"] = (
        "python task failed: RuntimeError: chain member A failed"
    )
    assert manager._chain_failed_member("t-chain", ["A", "B"]) is None
    for cancel, marked in [(True, False), (False, True), (False, False)]:
        for chain_output in (True, False):
            stale = "old" if not (cancel or marked or chain_output) else None
            manager, _ = _install(
                monkeypatch,
                {"t-chain": "CANCELLED", "t-c": "DONE"},
                {"t-chain": "cancelled" if marked else None},
                cancel=cancel,
                last_errors={"t-chain": stale},
            )
            outputs = None if chain_output else {"C": "c"}
            expected = RequestCancelledError if cancel or marked else RuntimeError
            with pytest.raises(expected) as raised:
                await manager.process_request(_info(outputs=outputs), SCHEDULE, WORKERS)
            if expected is RuntimeError:
                assert "t-chain" in str(raised.value)
                assert "(node B)" in str(raised.value)
            assert bool(manager._cancelled_requests) == cancel
        if cancel and not marked:
            rm.flowmesh_for_server().workflows.cancel.assert_awaited()
            s = await manager.get_request_status("req-fuse")
            o = s.batch_progress.overall_progress
            assert (o.physical_total_nodes, o.physical_completed_nodes) == (2, 2)
            assert _chains(s) == [(["A", "B"], "CANCELLED", None)]
    for status in ("CANCELLED", "CANCELLING"):
        manager, _ = _install(
            monkeypatch, {"t-chain": "CANCELLED", "t-c": status}, {"t-c": "cancelled"}
        )
        with pytest.raises(RequestCancelledError):
            await manager.process_request(_info(), SCHEDULE, WORKERS)


@pytest.mark.asyncio
async def test_unfused_dispatch_keeps_one_task_per_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, submit = _install(
        monkeypatch, dict.fromkeys(("t-a", "t-b", "t-c"), "DONE")
    )
    await manager.process_request(_info(fuse=False), SCHEDULE, WORKERS)
    assert submit.call_args.args[0].count("taskType: python") == 3
    assert manager._chain_map[("req-fuse", "batch-1")] == {}
    s = await manager.get_request_status("req-fuse")
    assert _chains(s) == []
    assert sorted(manager._task_node_map[("req-fuse", "batch-1")].values()) == [
        "A",
        "B",
        "C",
    ]
