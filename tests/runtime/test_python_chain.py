import pytest

from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.python_chain import detect_python_chains
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.support.data_specs import python_op

W = dict.fromkeys("ABCDEFG", ["w0"])


def _m(nodes, cands=W, outputs=None, cpu=frozenset()):
    g = RuntimeGraph(
        nodes=nodes,
        node_order=list(nodes),
        output_node_map=outputs or {},
        dsl_to_runtime={},
    )
    return [c.members for c in detect_python_chains(g, cands, cpu)]


def _pair(**kw):
    return {"A": python_op("A"), "B": python_op("B", "A", **kw)}


@pytest.mark.parametrize(
    "nodes, cands",
    [
        (_pair(condition={"node": "A"}), W),
        (_pair(skip_when_all_inputs_empty=True), W),
        (_pair(spec={"cache": True}), W),
        (_pair(spec={"image": "i"}), W),
        (_pair(spec={"timeout_omitted": False}), W),
        ({**_pair(), "C": python_op("C", "B")}, {**W, "C": ["w0", "w1"]}),
        ({**_pair(), "C": python_op("C", "B", condition={"node": "A"})}, W),
        ({"A": python_op("A"), "X": python_op("X"), "B": python_op("B", "A", "X")}, W),
        (_pair(), {**W, "B": ["w1"]}),
    ],
)
def test_ineligible_not_fused(nodes, cands) -> None:
    assert _m(nodes, cands) == []


def test_detect_output_fork_and_split(lumid_envs) -> None:
    p = _pair()
    assert _m(p) == [("A", "B")]
    split, c = {**W, "B": ["w1"]}, {"w0", "w1"}
    assert _m(p, split, cpu=c) == [("A", "B")]
    assert _m({**p, "C": python_op("C")}, {**split, "C": ["w0", "w1"]}, cpu=c) == []
    assert _m(_pair(spec={"gpu": {"type": "a100", "count": 1}}), split, cpu=c) == []
    assert _m(p, outputs={"A": "out"}) == _m({**p, "C": python_op("C", "A")}) == []
    assert _m({**p, "C": python_op("C", "A", "B")}) == [("B", "C")]
    long = {"A": python_op("A")}
    for node, parent in zip("BCDEFG", "ABCDEF"):
        long[node] = python_op(node, parent)
    g = RuntimeGraph(
        nodes=long, node_order=list(long), output_node_map={}, dsl_to_runtime={}
    )
    (plan,) = detect_python_chains(g, W)
    assert [c.members for c in FlowmeshRuntimeManager()._fit_chain(plan, g)] == [
        tuple("ABCDEF")
    ]


@pytest.mark.parametrize(
    "flags, expected", [((True, True), True), ((True, False), False), ((False,), False)]
)
def test_timeout_omitted_survives_dedupe_only_when_all_omitted(flags, expected):
    graphs = {
        str(i): RuntimeGraph(
            nodes={str(i): python_op(str(i), spec={"timeout_omitted": o})},
            node_order=[str(i)],
            output_node_map={},
            dsl_to_runtime={"S": [str(i)]},
        )
        for i, o in enumerate(flags)
    }
    (node,) = HaloOptimizer().optimize_graphs(graphs)[0].nodes.values()
    assert node.data_spec.timeout_omitted is expected
