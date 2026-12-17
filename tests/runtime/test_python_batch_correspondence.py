import pytest

from lumilake_server.runtime.python_batch_correspondence import (
    PartOwner,
    build_structural_groups,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.data_specs import python_op

PART = PartOwner(request_id="req-1", template_hash="tpl")
OTHER = PartOwner(request_id="req-2", template_hash="tpl")


def _groups(nodes, node_owners, owners=None):
    graph = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    return build_structural_groups(graph, owners or {"a": PART, "b": PART}, node_owners)


def _owned(ids):
    return {
        node_id: [("a" if node_id.startswith("a") else "b", node_id[1:])]
        for node_id in ids
    }


def test_same_step_across_questions_shares_a_group() -> None:
    nodes = {"a1": python_op("a1"), "b1": python_op("b1")}
    assert _groups(nodes, _owned(nodes)) == [("a1", "b1")]


def test_different_input_rows_stay_grouped() -> None:
    nodes = {
        "a1": python_op("a1", spec={"row_count": 2}),
        "b1": python_op("b1", spec={"row_count": 5}),
    }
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
    nodes = {"x": python_op("x"), "a1": python_op("a1", "x")}
    nodes["b1"] = python_op("b1", "x", spec=spec)
    assert _groups(nodes, _owned(nodes)) == []


def test_depth_and_ancestor_shape_separate() -> None:
    nodes = {
        "a0": python_op("a0"),
        "a1": python_op("a1", "a0"),
        "b0": python_op("b0"),
        "b1": python_op("b1", "b0"),
        "c1": python_op("c1"),
    }
    assert _groups(nodes, _owned(nodes)) == [("a0", "b0"), ("a1", "b1")]


def test_repeated_signature_in_one_slice_is_ambiguous() -> None:
    nodes = {"a1": python_op("a1"), "a2": python_op("a2"), "b1": python_op("b1")}
    owned = {
        "a1": [("a", "Step")],
        "a2": [("a", "Step")],
        "b1": [("b", "Step")],
    }
    assert _groups(nodes, owned) == []


def test_mixed_request_partition_is_left_out() -> None:
    nodes = {"a1": python_op("a1"), "b1": python_op("b1")}
    owners = {"a": PART, "b": OTHER}
    assert _groups(nodes, _owned(nodes), owners) == []
    mixed = {"a1": [("a", "1"), ("b", "1")], "b1": [("b", "1")]}
    assert _groups(nodes, mixed, owners) == []
