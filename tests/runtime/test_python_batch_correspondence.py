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


def test_same_step_across_questions_shares_a_group() -> None:
    nodes = {"a1": python_op("a1"), "b1": python_op("b1")}
    groups = _groups(nodes, {"a1": ["a"], "b1": ["b"]})
    assert [g.members for g in groups] == [("a1", "b1")]


def test_shape_differences_stay_apart() -> None:
    cases = [
        {"b1": python_op("b1", spec={"code": "def f(x):\n    return [x]"})},
        {"b1": python_op("b1", spec={"mode": "list"})},
        {"b1": python_op("b1", spec={"image": "img"})},
        {
            "b1": python_op(
                "b1",
                "x",
                spec={"plan": [{"kind": "stage", "node": "x", "path": "out"}]},
            )
        },
    ]
    for extra in cases:
        nodes = {"x": python_op("x"), "a1": python_op("a1", "x"), **extra}
        groups = _groups(nodes, {"x": ["a"], "a1": ["a"], "b1": ["b"]})
        assert all(len(g.members) == 1 for g in groups), extra


def test_depth_and_ancestor_shape_separate() -> None:
    nodes = {
        "a0": python_op("a0"),
        "a1": python_op("a1", "a0"),
        "b0": python_op("b0"),
        "b1": python_op("b1", "b0"),
        "c1": python_op("c1"),
    }
    groups = _groups(
        nodes, {"a0": ["a"], "a1": ["a"], "b0": ["b"], "b1": ["b"], "c1": ["c"]}
    )
    by_member = {g.members: g for g in groups}
    assert ("a1", "b1") in by_member
    assert not any("c1" in g.members and len(g.members) > 1 for g in groups)


def test_repeated_signature_in_one_slice_is_ambiguous() -> None:
    nodes = {"a1": python_op("a1"), "a2": python_op("a2"), "b1": python_op("b1")}
    groups = _groups(nodes, {"a1": ["a"], "a2": ["a"], "b1": ["b"]})
    assert all(len(g.members) == 1 for g in groups)


def test_mixed_request_partition_is_left_out() -> None:
    nodes = {"a1": python_op("a1"), "b1": python_op("b1")}
    owners = {"a": PART, "b": OTHER}
    groups = _groups(nodes, {"a1": ["a"], "b1": ["b"]}, owners)
    assert all(len(g.members) == 1 for g in groups)
    mixed = _groups(nodes, {"a1": ["a", "b"], "b1": ["b"]}, owners)
    assert [g.members for g in mixed] == [("b1",)]
