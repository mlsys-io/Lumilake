"""Fused python chains through process_request."""

import json
from types import SimpleNamespace

import pytest

from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.runtime.runtime_manager.conftest import python_result, serve
from tests.support.data_specs import runtime_op

SCHEDULE = Schedule(worker_assignment={"worker-1": ["A", "B", "C"]})


def _step(node, reads=None):
    plan = [] if reads is None else [{"kind": "stage", "node": reads}]
    deps = () if reads is None else (reads,)
    spec = {
        "code": "def f(x):\n    return x\n",
        "fn_name": "f",
        "plan": plan,
        "timeout_s": 600,
        "timeout_omitted": True,
    }
    return runtime_op(node, "python", "python", "", spec, {}, {}, dependencies=deps)


def _info(fuse=True):
    graph = RuntimeGraph(
        nodes={"A": _step("A"), "B": _step("B", "A"), "C": _step("C")},
        node_order=["A", "B", "C"],
        output_node_map={"B": "b", "C": "c"},
        dsl_to_runtime={},
    )
    info = RequestInfo(
        request_id="req-fuse",
        runtime_graphs={"g": graph},
        data_profile_graphs={},
        member_request_ids={"req-1", "req-2"},
        task_owner_members={"A": {"req-1"}, "B": {"req-2"}, "C": {"req-2"}},
        fuse_python_steps=fuse,
        fuse_python_members=frozenset({"req-1", "req-2"}) if fuse else frozenset(),
    )
    info.batch_id = "batch-1"
    info.runtime_graph = graph
    info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}, dsl_to_runtime={}
    )
    return info


def _install(monkeypatch, statuses, nodes, errors=None, cancel=False):
    manager, submitted = FlowmeshRuntimeManager(), []

    async def submit(task_yaml):
        submitted.append(task_yaml)
        return SimpleNamespace(
            tasks=[SimpleNamespace(task_id=t) for t in statuses], workflow_id="wf-1"
        )

    async def retrieve(task_id):
        return python_result({"items": [{"output": task_id}]})

    async def noop(wf):
        pass

    fm = SimpleNamespace(
        workflows=SimpleNamespace(submit=submit, cancel=noop),
        results=SimpleNamespace(retrieve=retrieve),
    )
    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: fm))
    serve(monkeypatch, statuses, nodes, errors)
    if cancel:
        orig = FlowmeshRuntimeManager.fetch_workflow_task_statuses

        async def _poll(self, wf, fields=None, cursor=None):
            if fields is None:
                self._cancelled_requests.add("req-fuse")
            return await orig(self, wf, fields=fields, cursor=cursor)

        monkeypatch.setattr(
            FlowmeshRuntimeManager, "fetch_workflow_task_statuses", _poll
        )
    return manager, submitted


def _chains(s):
    return [(c.members, c.status, c.member_reached) for c in s.batch_progress.chains]


@pytest.mark.asyncio
async def test_fused_dispatch_progress_owners_status_and_chain_map(
    monkeypatch: pytest.MonkeyPatch, job_storage
) -> None:
    manager, _ = _install(
        monkeypatch, {"t-chain": "DONE", "t-c": "DONE"}, {"t-chain": "B", "t-c": "C"}
    )
    await manager.process_request(_info(), SCHEDULE, ["worker-1"])
    chain_map = json.loads(
        job_storage.get_artifact("req-fuse", "runtime/batch-1/python-chain-map.json")[0]
    )
    assert chain_map == {"A": "B"}
    assert manager._request_task_ids[("req-1", "wf-1")] == ["t-chain"]
    assert sorted(manager._request_task_ids[("req-2", "wf-1")]) == ["t-c", "t-chain"]
    status = await manager.get_request_status("req-fuse")
    overall = status.batch_progress.overall_progress
    assert (overall.physical_total_nodes, overall.physical_completed_nodes) == (2, 2)
    assert _chains(status) == [(["A", "B"], "DONE", "B")]


@pytest.mark.asyncio
async def test_failed_and_cancelled_chains_report_grouped_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, _ = _install(
        monkeypatch,
        {"t-chain": "FAILED", "t-c": "DONE"},
        {"t-chain": "B", "t-c": "C"},
        {"t-chain": "python task failed: chain member A failed: ValueError: boom"},
    )
    with pytest.raises(RuntimeError, match="chain member A failed"):
        await manager.process_request(_info(), SCHEDULE, ["worker-1"])
    assert _chains(await manager.get_request_status("req-fuse")) == [
        (["A", "B"], "FAILED", "A")
    ]

    manager, _ = _install(
        monkeypatch,
        {"t-chain": "PENDING", "t-c": "PENDING"},
        {"t-chain": "B", "t-c": "C"},
        cancel=True,
    )
    with pytest.raises(RequestCancelledError):
        await manager.process_request(_info(), SCHEDULE, ["worker-1"])
    status = await manager.get_request_status("req-fuse")
    assert status.batch_progress.overall_progress.physical_completed_nodes == 0
    assert _chains(status) == [(["A", "B"], "PENDING", None)]


@pytest.mark.asyncio
async def test_unfused_dispatch_keeps_one_task_per_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, submitted = _install(
        monkeypatch,
        {"t-a": "DONE", "t-b": "DONE", "t-c": "DONE"},
        {"t-a": "A", "t-b": "B", "t-c": "C"},
    )
    await manager.process_request(_info(fuse=False), SCHEDULE, ["worker-1"])
    assert submitted[0].count("taskType: python") == 3
    assert manager._chain_map[("req-fuse", "batch-1")] == {}
    status = await manager.get_request_status("req-fuse")
    assert _chains(status) == []
    assert status.batch_progress.overall_progress.physical_total_nodes == 3


@pytest.mark.asyncio
async def test_mixed_consent_batch_fuses_only_the_opted_in_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = RuntimeGraph(
        nodes={
            "A": _step("A"),
            "B": _step("B", "A"),
            "D": _step("D"),
            "E": _step("E", "D"),
        },
        node_order=["A", "B", "D", "E"],
        output_node_map={"B": "b", "E": "e"},
        dsl_to_runtime={},
    )
    info = _info()
    info.runtime_graph = graph
    info.runtime_graphs = {"g": graph}
    info.task_owner_members = {
        "A": {"req-1"},
        "B": {"req-1"},
        "D": {"req-2"},
        "E": {"req-2"},
    }
    info.fuse_python_members = frozenset({"req-1"})
    manager, submitted = _install(
        monkeypatch,
        {"t-b": "DONE", "t-d": "DONE", "t-e": "DONE"},
        {"t-b": "B", "t-d": "D", "t-e": "E"},
    )
    schedule = Schedule(worker_assignment={"worker-1": ["A", "B", "D", "E"]})
    await manager.process_request(info, schedule, ["worker-1"])
    assert submitted[0].count("taskType: python") == 3
    assert info.python_chain_map == {"A": "B"}
