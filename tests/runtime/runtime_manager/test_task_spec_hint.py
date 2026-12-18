import pytest

from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp
from tests.support.data_specs import python_op, runtime_op


def _op(node_id: str, task_type: str = "api") -> RuntimeOp:
    return runtime_op(node_id, task_type, task_type, "", {}, {}, {})


@pytest.mark.asyncio
async def test_build_task_spec_pins_planned_gpu_nodes_and_offers_cpu_pool(
    flowmesh_manager,
) -> None:
    nodes = {name: _op(name) for name in ("c0", "c1", "c2")}
    nodes["n1"] = _op("n1", "inference")
    nodes["omni"] = _op("omni", "omni_text2image")
    graph = RuntimeGraph(
        nodes=nodes, node_order=list(nodes), output_node_map={}, dsl_to_runtime={}
    )
    schedule = Schedule(
        worker_assignment={
            "cpu-0": ["c0", "c2"],
            "cpu-1": ["c1"],
            "gpu-0": ["n1", "omni"],
            "gpu-1": [],
        }
    )
    request_info = RequestInfo("r", {}, {}, gpu_worker_ids={"gpu-0", "gpu-1"})

    spec, _, _ = await flowmesh_manager._build_task_spec(
        request_info=request_info,
        runtime_graph=graph,
        schedule=schedule,
    )
    annotations = (spec.get("metadata") or {}).get("annotations") or {}
    assert isinstance(annotations, dict)
    assert "source" not in annotations
    assert "request_id" not in annotations
    assert "trace_id" not in annotations
    assert "user_id" not in annotations
    schedule_hint = annotations.get("schedule_hint")
    assert isinstance(schedule_hint, dict)
    assert "node_schedule_in_epoch_order" not in schedule_hint
    assert schedule_hint["node_execution_order"] == ["c0", "c1", "n1", "c2", "omni"]
    assert schedule_hint["selected_worker"]["selected"] == {
        **dict.fromkeys(("c0", "c1", "c2"), ["cpu-0", "cpu-1"]),
        "n1": ["gpu-0"],
        "omni": ["gpu-0"],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("g, f", [({"a", "b"}, False), (set(), True), ({"b"}, False)])
async def test_build_task_spec_keeps_separate_placements_unfused(
    flowmesh_manager, g, f
) -> None:
    nodes = {"A": python_op("A"), "B": python_op("B", "A")}
    graph = RuntimeGraph(nodes=nodes, node_order=["A", "B"])
    info = RequestInfo("r", {"g": graph}, {}, gpu_worker_ids=g, fuse_python_steps=True)
    spec, _, _ = await flowmesh_manager._build_task_spec(
        info, graph, Schedule(worker_assignment={"a": ["A"], "b": ["B"]})
    )
    exp = (["B"], {"B": ["a", "b"]}) if f else (["A", "B"], {"A": ["a"], "B": ["b"]})
    hint = spec["metadata"]["annotations"]["schedule_hint"]
    assert [n["name"] for n in spec["spec"]["graph"]["nodes"]] == exp[0]
    assert info.python_chain_map == ({"A": "B"} if f else {})
    assert (hint["node_execution_order"], hint["selected_worker"]["selected"]) == exp


def _info(g, groups):
    return RequestInfo(
        "r",
        {"g": g},
        {},
        fuse_python_steps=True,
        batch_python_steps=True,
        structural_groups=groups,
    )


@pytest.mark.asyncio
async def test_build_task_spec_plans_batches_with_fused_chains(
    flowmesh_manager,
) -> None:
    nodes = {
        k: python_op(k, *p)
        for k, p in (("a0", ()), ("b0", ("a0",)), ("a1", ()), ("b1", ("a1",)))
    }
    g = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    info = _info(g, [("b0", "b1")])
    w = {"w0": list(nodes)}
    spec, _, _ = await flowmesh_manager._build_task_spec(
        info, g, Schedule(worker_assignment=w)
    )
    plan = info.python_batch_plan
    assert info.python_chain_map == {"a0": "b0", "a1": "b1"}
    assert plan and [b.units for b in plan.batches] == [(("a0", "b0"), ("a1", "b1"))]
    out = {n["name"]: n for n in spec["spec"]["graph"]["nodes"]}
    assert list(out) == ["b0"] and "batch member" in out["b0"]["spec"]["code"]


@pytest.mark.asyncio
async def test_build_task_spec_projects_list_readers_and_placement(
    flowmesh_manager,
) -> None:
    nodes = {"s0": _op("s0"), "s1": _op("s1")}
    for i in (0, 1):
        a, r = f"a{i}", f"l{i}"
        nodes[a] = python_op(a, f"s{i}")
        nodes[r] = runtime_op(
            r,
            "inference",
            "vllm",
            "m",
            {"type": "list", "node": a, "path": "value.items.output"},
            {},
            {},
            dependencies=[a],
            skip_when_all_inputs_empty=True,
        )
    g = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    w = {"w0": ["s0", "a0", "l0", "s1"], "w1": ["a1", "l1"]}
    spec, _, _ = await flowmesh_manager._build_task_spec(
        _info(g, [("a0", "a1")]), g, Schedule(worker_assignment=w)
    )
    out = {n["name"]: n for n in spec["spec"]["graph"]["nodes"]}
    assert set(out) == {"s0", "a0", "l0", "s1", "l1"} and out["a0"]["dependsOn"] == [
        "s0",
        "s1",
    ]
    assert [out[f"l{i}"]["spec"]["data"]["path"] for i in (0, 1)] == [
        f"value.lanes.q{i}.items.output" for i in (0, 1)
    ]
    sel = spec["metadata"]["annotations"]["schedule_hint"]["selected_worker"][
        "selected"
    ]
    assert sel["a0"] == ["w0", "w1"] and sel["l0"] == ["w0", "w1"]


@pytest.mark.asyncio
async def test_python_reader_binds_to_producer_lane(flowmesh_manager) -> None:
    nodes = {"a0": python_op("a0"), "a1": python_op("a1")}
    for i in (0, 1):
        nodes[f"r{i}"] = python_op(f"r{i}", f"a{i}")
        nodes[f"s{i}"] = python_op(f"s{i}", f"a{i}")
    g = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    info = _info(g, [("a0", "a1")])
    spec, _, _ = await flowmesh_manager._build_task_spec(
        info, g, Schedule(worker_assignment={"w0": list(nodes)})
    )
    out = {n["name"]: n for n in spec["spec"]["graph"]["nodes"]}
    assert set(out) == {"a0", "r0", "r1", "s0", "s1"}
    for i in (0, 1):
        assert out[f"s{i}"]["spec"]["code"].count(f'"lane": "q{i}"') == 1
