from lumilake_server.data_specs import PythonData
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.python_chain import detect_python_chains
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.support.data_specs import python_op

W = dict.fromkeys("ABCDEFG", ["w0"])


def _m(nodes, cands=W, cpu=(), outputs=None):
    g = RuntimeGraph(nodes=nodes, node_order=list(nodes), output_node_map=outputs or {})
    return list(detect_python_chains(g, cands, set(cpu)))


def _pair(**kw):
    return {"A": python_op("A"), "B": python_op("B", "A", **kw)}


def test_ineligible_not_fused() -> None:
    cases = [
        (_pair(condition={"node": "A"}), W),
        (_pair(skip_when_all_inputs_empty=True), W),
        (_pair(spec={"cache": True}), W),
        (_pair(spec={"image": "i"}), W),
        (_pair(spec={"timeout_omitted": False}), W),
        ({**_pair(), "C": python_op("C", "B")}, {**W, "C": ["w0", "w1"]}),
        ({**_pair(), "C": python_op("C", "B", condition={"node": "A"})}, W),
        ({"A": python_op("A"), "X": python_op("X"), "B": python_op("B", "A", "X")}, W),
        (_pair(), {**W, "B": ["w1"]}),
    ]
    for nodes, cands in cases:
        assert _m(nodes, cands) == []


def test_detect_output_fork_and_split(lumid_envs) -> None:
    p, q = _pair(), {"spec": {"gpu": {"count": 1}}}
    split, c = {**W, "B": ["w1"]}, {"w0", "w1"}
    assert _m(p) == [("A", "B")]
    assert _m({**p, "C": python_op("C")}, {**split, "C": ["w0", "w1"]}, c) == []
    assert _m({"A": python_op("A", **q), "B": python_op("B", "A", **q)}, split, c) == []
    assert _m(p, outputs={"A": "out"}) == _m({**p, "C": python_op("C", "A")}) == []
    assert _m({**p, "C": python_op("C", "A", "B")}) == [("B", "C")]
    off = {"timeout_omitted": False}
    m = {"X": python_op("X"), "Y": python_op("Y", "X", spec=off)}
    m.update(A=python_op("A", "Y"), B=python_op("B", "A", "X"))
    assert _m(m, outputs={"B": "b"}) == [("A", "B")]
    nodes = {"A": python_op("A")}
    for prev, n in zip("ABCDEF", "BCDEFG"):
        nodes[n] = python_op(n, prev)
    g = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    (plan,) = detect_python_chains(g, W)
    assert list(FlowmeshRuntimeManager()._fit_chain(plan, g)) == [tuple("ABCDEF")]


def test_timeout_omitted_survives_dedupe_only_when_all_omitted() -> None:
    for flags, expected in [((1, 1), True), ((1, 0), False), ((0,), False)]:
        graphs = {
            str(i): RuntimeGraph(
                nodes={str(i): python_op(str(i), spec={"timeout_omitted": bool(o)})},
                node_order=[str(i)],
                dsl_to_runtime={"S": [str(i)]},
            )
            for i, o in enumerate(flags)
        }
        (node,) = HaloOptimizer().optimize_graphs(graphs)[0].nodes.values()
        assert isinstance(node.data_spec, PythonData)
        assert node.data_spec.timeout_omitted is expected
