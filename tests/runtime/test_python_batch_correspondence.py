from lumilake_server.graphs import Graph
from lumilake_server.parser.entry import parse_workflow
from lumilake_server.runtime import python_batch_correspondence as pbc
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from tests.support.data_specs import python_op

P, Q = pbc.PartOwner("r", "t"), pbc.PartOwner("r2", "t")
S = {"a1": [("a", "S")], "b1": [("b", "S")]}
T = {"a1": [("a", "S")], "b1": [("b", "T")]}
W = {"a1": [("a", "S"), ("b", "S")], "b1": [("b", "S")]}
G = pbc.build_structural_groups


def _g(nodes, owned=S, b=P):
    return G(RuntimeGraph(nodes=nodes, node_order=list(nodes)), {"a": P, "b": b}, owned)


def test_boundaries():
    pair = {"a1": python_op("a1"), "b1": python_op("b1")}
    rows = {k: python_op(k, spec={"row_count": n}) for k, n in (("a1", 2), ("b1", 5))}
    amb = {k: python_op(k) for k in ("a1", "a2", "b1")}
    x = {"x": python_op("x"), "a1": python_op("a1", "x"), "b1": python_op("b1", "x")}
    assert _g(rows) == [("a1", "b1")]
    assert _g(pair, T) == [] and _g(pair, b=Q) == [] and _g(pair, W, Q) == []
    assert _g(amb, {**S, "a2": S["a1"]}) == []
    for spec in ({"code": "x"}, {"mode": "list"}, {"image": "img"}):
        assert _g({**x, "b1": python_op("b1", "x", spec=spec)}) == []
    op = {"id": "S", "op": "LambdaOp", "inputs": ["t"], "mode": "list", "fn_name": "f"}
    op["code"] = "def f(c): return [c[0][0]]"
    y = {"name": "sh", "inputs": {"t": []}, "ops": [op]}
    y["outputs"] = [{"name": "o", "ref": "S"}]
    nodes, parts, owned = {}, {}, {}
    for n, t in (("q0", "one"), ("q1", "two")):
        spec = parse_workflow("yaml", y, {"t": [t]}, n, 0, n)[n]
        key = f"request::req::{n}::tpl"
        graph = Graph.from_entries(spec).compile(t=[t])
        built = RuntimeGraphBuilder().build(graph, node_prefix=key)
        nodes.update(built.nodes)
        parts[key] = P
        for o, ids in built.dsl_to_runtime.items():
            owned.update({i: [(key, spec.authored_ids[o])] for i in ids})
    merged = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    assert [len(x) for x in G(merged, parts, owned)] == [2]
