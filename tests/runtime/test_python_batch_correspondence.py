import pytest

from lumilake_server.graphs import Graph
from lumilake_server.parser.entry import parse_workflow
from lumilake_server.runtime.python_batch_correspondence import (
    PartOwner,
    build_structural_groups,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from tests.support.data_specs import python_op

PART = PartOwner(request_id="req-1", template_hash="tpl")
OTHER = PartOwner(request_id="req-2", template_hash="tpl")


def _groups(nodes, node_owners, owners=None):
    return build_structural_groups(
        RuntimeGraph(nodes=nodes, node_order=list(nodes)),
        owners or {"a": PART, "b": PART},
        node_owners,
    )


def _owned(ids):
    return {n: [("a" if n.startswith("a") else "b", n[1:])] for n in ids}


def test_different_input_rows_stay_grouped() -> None:
    nodes = {k: python_op(k, spec={"row_count": v}) for k, v in (("a1", 2), ("b1", 5))}
    assert _groups(nodes, _owned(nodes)) == [("a1", "b1")]


def test_different_dsl_position_stays_apart() -> None:
    nodes = {"a1": python_op("a1"), "b1": python_op("b1")}
    owned = {"a1": [("a", "Step")], "b1": [("b", "OtherStep")]}
    assert _groups(nodes, owned) == []


@pytest.mark.parametrize(
    "spec",
    [
        {"code": "def f(x):\n    return [x]"},
        {"mode": "list"},
        {"image": "img"},
        {"plan": [{"kind": "stage", "node": "x", "path": "out"}]},
    ],
)
def test_shape_differences_stay_apart(spec) -> None:
    nodes = {
        "x": python_op("x"),
        "a1": python_op("a1", "x"),
        "b1": python_op("b1", "x", spec=spec),
    }
    assert _groups(nodes, _owned(nodes)) == []


def test_repeated_signature_in_one_slice_is_ambiguous() -> None:
    nodes = {k: python_op(k) for k in ("a1", "a2", "b1")}
    owned = {"a1": [("a", "Step")], "a2": [("a", "Step")], "b1": [("b", "Step")]}
    assert _groups(nodes, owned) == []


def test_mixed_request_partition_is_left_out() -> None:
    nodes = {"a1": python_op("a1"), "b1": python_op("b1")}
    owners = {"a": PART, "b": OTHER}
    assert _groups(nodes, _owned(nodes), owners) == []
    mixed = {"a1": [("a", "1"), ("b", "1")], "b1": [("b", "1")]}
    assert _groups(nodes, mixed, owners) == []


def test_yaml_slices_of_one_template_group_by_authored_id() -> None:
    yaml = {
        "name": "shared",
        "inputs": {"text": []},
        "outputs": [{"name": "out", "ref": "Step"}],
        "ops": [
            {
                "id": "Step",
                "op": "LambdaOp",
                "inputs": ["text"],
                "mode": "list",
                "fn_name": "step",
                "code": "def step(cols):\n    return [cols[0][0]]\n",
            }
        ],
    }
    nodes, parts, owners = {}, {}, {}
    for name, text in (("q0", "one"), ("q1", "two")):
        spec = parse_workflow("yaml", yaml, {"text": [text]}, name, 0, name)[name]
        key = f"request::req::{name}::tpl"
        graph = RuntimeGraphBuilder().build(
            Graph.from_entries(spec).compile(text=[text]), node_prefix=key
        )
        nodes.update(graph.nodes)
        parts[key] = PART
        for op_id, node_ids in graph.dsl_to_runtime.items():
            for node_id in node_ids:
                owners[node_id] = [(key, spec.authored_ids[op_id])]
    merged = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    assert [len(g) for g in build_structural_groups(merged, parts, owners)] == [2]
