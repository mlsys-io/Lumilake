from functools import partial

import pytest
from flowmesh.models.result import PythonResult

from lumilake_server.runtime.memo import ReuseIneligible as R
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder as B
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.runtime.test_memo_model_programs import pipe  # noqa: F401,F811
from tests.support.workflows import compile_yaml as Y

IMG, REV = "sha256:" + "a" * 64, ", revision: " + "b" * 40
HEAD = (
    'reuse: true\ninputs: {Q: [a, b, a, a], S: ["0", "1", "0", "1"], Z: [x]}\nops:\n'
    "- {id: G, op: LambdaOp, inputs: [Z], fn_name: g, code: 'def g(c): return c[0]'}\n"
)
CHAT = (
    "- {id: A, op: LLMChatOp, inputs: [Q], config: {model: m, %s}%s,"
    " rowwise_template: '{q}', messages: [{role: user, content: p}],"
    " rowwise_columns: [{label: q, node: %s}]%s}\n"
)
SAMPLED = "temperature: 0.5, seed: 3, n: 2"
COMP = (
    "- {id: A, op: LLMCompletionOp, prompt: Q,"
    " config: {model: m, temperature: 0, seed: 3}%s}\n"
)
SEEDED = CHAT % ("temperature: 0.5", REV, "Q", ", rowwise_seed: {node: S}")
PLAIN = CHAT % (SAMPLED, REV, "Q", "")
CASES = [(PLAIN, 2, 4, 1), (SEEDED, 3, 4, 2), (COMP % REV, 4, 1, 0)]


def trio(graph):
    base = next(i for i in graph.nodes if i.endswith("__memo")).removesuffix("__memo")
    return [graph.nodes[base + suffix] for suffix in ("__memo", "__infer", "")]


def build(op, image=IMG, head=HEAD):
    text = head + op + "outputs: [{name: out, ref: A}]\n"
    return B(worker_image_digest=image).build(Y(text))


@pytest.mark.parametrize("op,misses,receipts,left", CASES)
def test_trio(pipe, op, misses, receipts, left):  # noqa: F811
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
    result = PythonResult.model_validate({"value": cold, "exit_code": 0})
    resolve = FlowmeshRuntimeManager()._resolve_output_items
    assert resolve(result, public.node_id) == cold["items"]
    cached = cold["items"] if shape.whole else "X"
    look, mixed = run({keys[0]: cached})
    assert len(look["items"]) == left
    assert [i["index"] for i in mixed["items"]] == list(range(len(mixed["items"])))
    assert mixed["receipts"][0]["disposition"] == "served"
    values = [cold["items"]] if shape.whole else [i["output"] for i in cold["items"]]
    look, hot = run(dict(zip(keys, values)))
    assert look["items"] == [] and hot["items"] == cold["items"]
    empty = [dict(e, values=[]) for e in plan]
    look, none = partial(pipe, empty, whole=shape.whole, seed=shape.seed)({})
    assert look["items"] == [] and none["items"] == []


@pytest.mark.parametrize(
    "op,kw,reason",
    [
        (PLAIN, {"image": None}, R.UNAVAILABLE_VERSION),
        (PLAIN, {"head": HEAD.replace("true", "false")}, R.DISABLED),
        (CHAT % (SAMPLED, "", "Q", ""), {}, R.UNPINNED),
        (CHAT % (SAMPLED, REV, "G, path: items.output", ""), {}, R.UNSUPPORTED_INPUT),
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
