from typing import Any

import pytest

from lumilake_server.graphs import Graph
from lumilake_server.ops import RecordKey
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.runtime_graph import (
    RuntimeGraph,
    RuntimeGraphBuilder,
    make_chunk_group_key,
)
from lumilake_server.runtime.runtime_ops import RuntimeOp
from tests.support.data_specs import runtime_op


def _sampling_graph(scope: str, op_ids: list[str], **inference: Any) -> RuntimeGraph:
    nodes = {
        f"{scope}__{op_id}": runtime_op(
            f"{scope}__{op_id}",
            "inference",
            "vllm",
            "model-a",
            {},
            {},
            {"temperature": 0.7, **inference},
            samples=True,
        )
        for op_id in op_ids
    }
    return RuntimeGraph(
        nodes=nodes,
        node_order=[*nodes],
        output_node_map={},
        dsl_to_runtime={op_id: [f"{scope}__{op_id}"] for op_id in op_ids},
    )


@pytest.mark.parametrize(
    ("scopes", "op_ids", "inference", "expected"),
    [
        (("wf",), ["AskA", "AskB"], {}, 2),
        (("wf",), ["AskA", "AskB"], {"seed": 7}, 2),
        (("wf", make_chunk_group_key("wf", 1)), ["Ask"], {}, 1),
        (("wf", make_chunk_group_key("wf", 1)), ["Ask"], {"seed": 7}, 1),
        (("wf_a", "wf_b"), ["Ask"], {"seed": 7}, 2),
    ],
)
def test_dedupe_scopes_a_draw_to_its_logical_op(
    scopes: tuple[str, ...], op_ids: list[str], inference: dict[str, Any], expected: int
) -> None:
    graphs = {scope: _sampling_graph(scope, op_ids, **inference) for scope in scopes}
    merged, _, _ = HaloOptimizer().optimize_graphs(graphs)
    assert merged.node_count == expected


def _build_scoped_graph(scope: str) -> RuntimeGraph:
    root_id = f"{scope}__root"
    child_id = f"{scope}__child"
    root_label = f"input_{scope}_Stock_1001"
    child_label = f"context_{scope}_root_2002"

    root = runtime_op(
        node_id=root_id,
        task_type="inference",
        backend="vllm",
        model="meta-llama/Llama-3.1-8B-Instruct",
        data_spec={
            "type": "graph_template",
            "template": {
                "name": "format",
                "columns": [
                    {
                        "label": root_label,
                        "data": {"type": "list", "items": ["NVDA"]},
                    }
                ],
                "options": {
                    "format": {"messages": [{"content": f"Stock={{{root_label}}}"}]}
                },
            },
        },
        model_spec={},
        inference_spec={"echo": True, "temperature": 0.0},
        dependencies=(),
    )
    child = runtime_op(
        node_id=child_id,
        task_type="inference",
        backend="vllm",
        model="meta-llama/Llama-3.1-8B-Instruct",
        data_spec={
            "type": "graph_template",
            "template": {
                "name": "format",
                "columns": [
                    {
                        "label": child_label,
                        "node": root_id,
                        "path": "items.output",
                    }
                ],
                "options": {
                    "format": {"messages": [{"content": f"Ctx={{{child_label}}}"}]}
                },
            },
        },
        model_spec={},
        inference_spec={"echo": True, "temperature": 0.0},
        dependencies=(root_id,),
    )
    return RuntimeGraph(
        nodes={root_id: root, child_id: child},
        node_order=[root_id, child_id],
        output_node_map={},
        dsl_to_runtime={},
    )


def test_optimize_graphs_dedupes_scoped_label_variants() -> None:
    optimizer = HaloOptimizer()
    runtime_graphs = {
        "graph_a": _build_scoped_graph("A"),
        "graph_b": _build_scoped_graph("B"),
    }

    merged, _, _ = optimizer.optimize_graphs(runtime_graphs)

    assert merged.node_count == 2


def test_optimize_graphs_dedupes_prefix_only_differences() -> None:
    optimizer = HaloOptimizer()

    def _graph(scope: str) -> RuntimeGraph:
        seed_id = f"{scope}__seed"
        infer_id = f"{scope}__infer"
        return RuntimeGraph(
            nodes={
                seed_id: runtime_op(
                    node_id=seed_id,
                    task_type="inference",
                    backend="dummy",
                    model="dummy-model",
                    data_spec={"type": "list", "items": ["a", "b"]},
                    model_spec={},
                    inference_spec={"temperature": 0.0},
                    dependencies=(),
                ),
                infer_id: runtime_op(
                    node_id=infer_id,
                    task_type="inference",
                    backend="dummy",
                    model="dummy-model",
                    data_spec={
                        "type": "graph_template",
                        "template": {
                            "name": "format",
                            "columns": [
                                {
                                    "label": "x",
                                    "node": seed_id,
                                    "path": "items.output",
                                }
                            ],
                            "options": {"format": {"messages": [{"content": "{x}"}]}},
                        },
                    },
                    model_spec={},
                    inference_spec={"temperature": 0.0},
                    dependencies=(seed_id,),
                ),
            },
            node_order=[seed_id, infer_id],
            output_node_map={},
            dsl_to_runtime={},
        )

    merged, _, _ = optimizer.optimize_graphs(
        {"g1": _graph("req1"), "g2": _graph("req2")}
    )
    assert merged.node_count == 2


def test_dedupe_remaps_placeholder_refs_in_api_spec() -> None:
    """When dedupe merges an API predecessor, ``${node.path}`` references to it
    inside a downstream ``api_spec`` body must be remapped to the canonical node,
    or the placeholder would name a node that no longer exists."""
    api0 = runtime_op(
        node_id="Api0",
        task_type="api",
        backend="api",
        model="model-a",
        data_spec={},
        model_spec={},
        inference_spec={},
        api_spec={
            "json": {
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "hello"}],
            }
        },
        dependencies=(),
    )
    api1 = runtime_op(
        node_id="Api1",
        task_type="api",
        backend="api",
        model="model-a",
        data_spec={},
        model_spec={},
        inference_spec={},
        api_spec={
            "json": {
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "hello"}],
            }
        },
        dependencies=(),
    )
    downstream = runtime_op(
        node_id="Down",
        task_type="api",
        backend="api",
        model="model-a",
        data_spec={},
        model_spec={},
        inference_spec={},
        api_spec={
            "json": {
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "${Api1.items.0.output}"}],
            }
        },
        dependencies=("Api1",),
    )
    graph = RuntimeGraph(
        nodes={"Api0": api0, "Api1": api1, "Down": downstream},
        node_order=["Api0", "Api1", "Down"],
        output_node_map={"Down": "result"},
        dsl_to_runtime={},
    )

    optimized, _, _ = HaloOptimizer().optimize_graphs({"wf": graph})

    assert optimized.node_count == 2
    down = optimized.nodes["Down"]
    assert down.dependencies == ("Api0",)
    assert down.api_spec["json"]["messages"] == [
        {"role": "user", "content": "${Api0.items.0.output}"}
    ]


def test_dedupe_keys_on_condition_and_preserves_it() -> None:
    """Two ops identical except for ``condition`` must not be merged, and a
    surviving op must keep its ``condition`` through the rebuild."""

    def _op(node_id: str, expr: str) -> RuntimeOp:
        return runtime_op(
            node_id=node_id,
            task_type="inference",
            backend="vllm",
            model="model-a",
            data_spec={},
            model_spec={},
            inference_spec={"temperature": 0.0},
            dependencies=(),
            condition={"node": "gate", "expr": expr},
        )

    graph = RuntimeGraph(
        nodes={
            "A": _op("A", "gate == 'on'"),
            "B": _op("B", "gate == 'off'"),
        },
        node_order=["A", "B"],
        output_node_map={},
        dsl_to_runtime={},
    )

    optimized, _, _ = HaloOptimizer().optimize_graphs({"wf": graph})

    assert optimized.node_count == 2
    assert optimized.nodes["A"].condition == {"node": "gate", "expr": "gate == 'on'"}
    assert optimized.nodes["B"].condition == {"node": "gate", "expr": "gate == 'off'"}


def test_dedupe_merges_ops_with_identical_condition() -> None:
    """Two ops with the same ``condition`` are still dedupable, and the merged
    op keeps the condition and its empty-input skip."""

    def _op(node_id: str) -> RuntimeOp:
        return runtime_op(
            node_id=node_id,
            task_type="inference",
            backend="vllm",
            model="model-a",
            data_spec={},
            model_spec={},
            inference_spec={"temperature": 0.0},
            dependencies=(),
            condition={"node": "gate", "expr": "gate == 'on'"},
            skip_when_all_inputs_empty=True,
        )

    graph = RuntimeGraph(
        nodes={"C": _op("C"), "D": _op("D")},
        node_order=["C", "D"],
        output_node_map={},
        dsl_to_runtime={},
    )

    optimized, _, _ = HaloOptimizer().optimize_graphs({"wf": graph})

    assert optimized.node_count == 1
    (survivor,) = optimized.nodes.values()
    assert survivor.condition == {"node": "gate", "expr": "gate == 'on'"}
    assert survivor.skip_when_all_inputs_empty is True


def test_dedupe_remaps_condition_node_reference() -> None:
    """A surviving op's ``condition.node`` must be remapped when it references
    a predecessor that dedupe merged away, or the gate would name a node that
    no longer exists."""

    def _op(node_id: str) -> RuntimeOp:
        return runtime_op(
            node_id=node_id,
            task_type="inference",
            backend="vllm",
            model="model-a",
            data_spec={},
            model_spec={},
            inference_spec={"temperature": 0.0},
            dependencies=(),
        )

    a = _op("A")
    b = _op("B")
    c = runtime_op(
        node_id="C",
        task_type="inference",
        backend="vllm",
        model="model-a",
        data_spec={},
        model_spec={},
        inference_spec={"temperature": 0.0},
        dependencies=("B",),
        condition={"node": "B", "expr": "B == 'ok'"},
    )
    graph = RuntimeGraph(
        nodes={"A": a, "B": b, "C": c},
        node_order=["A", "B", "C"],
        output_node_map={"C": "result"},
        dsl_to_runtime={},
    )

    optimized, _, _ = HaloOptimizer().optimize_graphs({"wf": graph})

    assert optimized.node_count == 2
    assert optimized.nodes["C"].dependencies == ("A",)
    assert optimized.nodes["C"].condition == {"node": "A", "expr": "B == 'ok'"}


def test_dedupe_keys_on_output_enforcement() -> None:
    base = runtime_op("A", "inference", "vllm", "m", {}, {}, {"temperature": 0.0})
    nodes = {
        n: base.model_copy(
            update={"node_id": n, "output_enforcement": {"text_regex": r}}
        )
        for n, r in (("A", "a"), ("B", "a"), ("F", "F"))
    }
    merged = HaloOptimizer().optimize_graphs(
        {"wf": RuntimeGraph(nodes=nodes, node_order=[*nodes], output_node_map={})}
    )
    assert merged[0].nodes["F"].output_enforcement == {"text_regex": "F"}


def test_dedupe_keeps_a_keyed_op_whose_key_is_read_off_its_own_rows() -> None:
    """A key read off the op's own rows names an input, whose id carries the
    workflow name and the slice. Two jobs of differently named workflows that
    compute the same keyed op must still merge, so that node id stays out of the
    signature while the key's path stays in it."""

    def keyed(scope: str, path: str) -> RuntimeGraph:
        """A one-node graph whose op declares a key path read off its own rows."""
        node_id = f"{scope}__Mark"
        op = runtime_op(node_id, "python", "python", "", {"code": "x"}, {}, {})
        keys = {node_id: RecordKey(node=f"input_{scope}", path=path)}
        return RuntimeGraph(nodes={node_id: op}, node_order=[node_id], record_keys=keys)

    def merged(paths: tuple[str, str]) -> int:
        graphs = {s: keyed(s, p) for s, p in zip(("one", "two"), paths)}
        return HaloOptimizer().optimize_graphs(graphs)[0].node_count

    assert (merged(("id", "id")), merged(("id", "case"))) == (1, 2)


def test_dedupe_ignores_a_declared_op_name_a_non_storing_build_leaves_out() -> None:
    """A non-storing build carries no op names, so two graphs that differ only in
    declared op name still merge."""

    def build(declared: str) -> RuntimeGraph:
        payload = {
            "name": "named",
            "inputs": {"Rows": ['{"id": "a"}']},
            "ops": [
                {
                    "id": declared,
                    "op": "LambdaOp",
                    "inputs": ["Rows"],
                    "fn_name": "mark",
                    "mode": "row",
                    "code": "def mark(c):\n    return c[0]\n",
                    "key": {"node": "Rows", "path": "id"},
                },
                {
                    "id": "Out",
                    "op": "LambdaOp",
                    "inputs": [declared],
                    "fn_name": "echo",
                    "mode": "row",
                    "code": "def echo(c):\n    return c[0]\n",
                },
            ],
            "outputs": [{"name": "out", "ref": "Out"}],
        }
        spec = next(iter(parse_yaml_payload(payload).values()))
        compiled = Graph.from_json(spec["graph"]).compile(**spec["inputs"])
        return RuntimeGraphBuilder().build(compiled, node_prefix=declared)

    merged, _, _ = HaloOptimizer().optimize_graphs(
        {"one": build("Answer"), "two": build("Respond")}
    )
    assert merged.node_count - len(merged.output_node_map) == 1
