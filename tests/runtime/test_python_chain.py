"""Eligibility rules for fused python chains."""

import pytest

from lumilake_server.runtime.python_chain import detect_python_chains
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.support.data_specs import runtime_op

W = dict.fromkeys("ABCD", ["w0"])
COND = {"node": "A", "equals": "x"}


def _s(n, *reads, cond=None, skip=False, **spec):
    data = {
        "code": "def f(x):\n    return x\n",
        "fn_name": "f",
        "timeout_omitted": True,
        "plan": [{"kind": "stage", "node": d} for d in reads],
        **spec,
    }
    return runtime_op(
        n,
        "python",
        "python",
        "",
        data,
        {},
        {},
        dependencies=reads,
        condition=cond,
        skip_when_all_inputs_empty=skip,
    )


def _m(nodes, cands=W, outputs=None):
    g = RuntimeGraph(
        nodes=nodes,
        node_order=list(nodes),
        output_node_map=outputs or {},
        dsl_to_runtime={},
    )
    return [c.members for c in detect_python_chains(g, cands)]


def _p(**kw):
    return {"A": _s("A"), "B": _s("B", "A", **kw)}


def _line(**kw):
    return {**_p(), "C": _s("C", "B", **kw)}


@pytest.mark.parametrize(
    "nodes, cands",
    [
        (_p(cond=COND), W),
        (_p(skip=True), W),
        (_p(cache=True), W),
        (_p(image="i"), W),
        (_p(timeout_omitted=False), W),
        (_line(), {**W, "C": ["w0", "w1"]}),
        (_line(cond=COND), W),
        ({"A": _s("A"), "X": _s("X"), "B": _s("B", "A", "X")}, W),
        (_p(), {**W, "B": ["w1"]}),
    ],
)
def test_ineligible_not_fused(nodes, cands) -> None:
    assert _m(nodes, cands) == []


def test_detect_output_fork_and_split(lumid_envs) -> None:
    assert _m(_p()) == [("A", "B")]
    assert _m(_p(), outputs={"A": "out"}) == []
    assert _m({"A": _s("A"), "B": _s("B", "A"), "C": _s("C", "A")}) == []
    assert _m({**_p(), "C": _s("C", "A", "B")}) == [("B", "C")]
    long = {
        n: _s(n, *r, timeout_s=1500)
        for n, r in (("A", ()), ("B", ("A",)), ("C", ("B",)))
    }
    g = RuntimeGraph(
        nodes=long, node_order=list(long), output_node_map={}, dsl_to_runtime={}
    )
    (plan,) = detect_python_chains(g, W)
    assert [c.members for c in FlowmeshRuntimeManager()._fit_chain(plan, g)] == [
        ("A", "B")
    ]
