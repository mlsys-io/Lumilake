import json
from functools import partial

import pytest
from flowmesh.models.result import PythonResult

from lumilake_server.runtime.memo_types import ReuseIneligible as R
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.support.memo_graph import (
    CASES,
    CHAT,
    HEAD,
    PLAIN,
    REV,
    SAMPLED,
    build,
    trio,
)


@pytest.mark.parametrize("op,misses,receipts", CASES)
def test_trio(pipe, op, misses, receipts):
    g = build(op)
    lookup, infer, public = trio(g)
    flags = [(n.task_type, n.skip_when_all_inputs_empty) for n in trio(g)]
    assert flags == [("python", False), ("inference", True), ("python", False)]
    assert g.dsl_to_runtime[public.node_id] == [public.node_id]
    assert g.output_node_map == {public.node_id: "out"}
    assert g.output_paths == {public.node_id: "items.output"}
    deps = (infer.dependencies, public.dependencies)
    assert deps == ((lookup.node_id,), (lookup.node_id, infer.node_id))
    shape = lookup.data_spec.memo
    plan = [e.model_dump(mode="json", exclude_none=True) for e in lookup.data_spec.plan]
    run = partial(pipe, plan, whole=shape.whole, seed=shape.seed, sampled=shape.sampled)
    look, cold = run({})
    keys = [r["key"] for r in cold["receipts"]]
    assert (len(look["items"]), len(keys)) == (misses, receipts)
    assert [i["index"] for i in cold["items"]] == list(range(len(cold["items"])))
    if not shape.whole:
        sent = ["s" + json.dumps(i) for i in look["items"]]
        at = {n: k for k, unit in enumerate(look["units"]) for n in unit["at"]}
        assert [i["output"] for i in cold["items"]] == [sent[at[n]] for n in sorted(at)]
    result = PythonResult.model_validate({"value": cold, "exit_code": 0})
    resolve = FlowmeshRuntimeManager()._resolve_output_items
    assert resolve(result, public.node_id) == cold["items"]
    values = [cold["items"]] if shape.whole else [i["output"] for i in cold["items"]]
    look, hot = run(dict(zip(keys, values)))
    assert look["items"] == [] and hot["items"] == cold["items"]


@pytest.mark.parametrize(
    "op,kw,reason",
    [
        (PLAIN, {"image": None}, R.UNAVAILABLE_VERSION),
        (PLAIN, {"head": HEAD.replace("true", "false")}, R.DISABLED),
        (CHAT % (SAMPLED, "", "Q", ""), {}, R.UNPINNED),
        (CHAT % (SAMPLED, REV, "G, path: items.output", ""), {}, R.UNSUPPORTED_INPUT),
        (CHAT % (SAMPLED, REV, "Q", ", return_history: true"), {}, R.MODEL_SHAPE),
        (PLAIN.replace(" rowwise_template: '{q}',", ""), {}, R.AGGREGATE),
    ],
)
def test_bypass_keeps_the_ordinary_node(op, kw, reason):
    g = build(op, **kw)
    (node,) = [n for n in g.nodes.values() if n.task_type == "inference"]
    assert len(g.nodes) == 2 and node.memo is reason


def test_false_condition_reaches_all_three():
    gate = ", condition: {node: G, expr: \"G == 'x'\"}"
    g = build(CHAT % (SAMPLED, REV, "Q", gate))
    nodes = trio(g)
    assert len({str(n.condition) for n in nodes}) == 1 and nodes[0].condition
    assert all("G" in n.dependencies for n in nodes)
