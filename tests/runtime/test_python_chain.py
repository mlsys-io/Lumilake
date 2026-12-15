"""Eligibility rules for fused python chains."""

import pytest

from lumilake_server.runtime.python_chain import detect_python_chains
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.support.data_specs import runtime_op

W = {"A": ["w0"], "B": ["w0"], "C": ["w0"], "D": ["w0"]}
COND = {"node": "A", "equals": "x"}


def _step(node, reads=(), cond=None, skip=False, **f):
    plan = [{"kind": "stage", "node": d} for d in reads]
    spec = {
        "code": "def f(x):\n    return x\n",
        "fn_name": "f",
        "timeout_omitted": True,
        **f,
        "plan": plan,
    }
    return runtime_op(
        node,
        "python",
        "python",
        "",
        spec,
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


def _p(**b):
    return {"A": _step("A"), "B": _step("B", ("A",), **b)}


def test_detect_and_exclusions() -> None:
    assert _m(_p()) == [("A", "B")]
    assert _m(_p(), outputs={"A": "out"}) == []
    fork = {"A": _step("A"), "B": _step("B", ("A",)), "C": _step("C", ("A",))}
    assert _m(fork) == []


@pytest.mark.parametrize(
    "nodes, cands",
    [
        (_p(cond=COND), W),
        (
            {
                "A": _step("A"),
                "B": _step("B", ("A",)),
                "C": _step("C", ("B",), cond=COND),
            },
            W,
        ),
        ({"A": _step("A"), "X": _step("X"), "B": _step("B", ("A", "X"))}, W),
        (
            {"A": _step("A"), "B": _step("B", ("A",)), "C": _step("C", ("B",))},
            {**W, "C": ["w0", "w1"]},
        ),
        (_p(skip=True), W),
        (_p(cache=True), W),
        (_p(image="img:1"), W),
        (_p(timeout_omitted=False), W),
        (_p(), {"A": ["w0"], "B": ["w1"], "C": ["w0"], "D": ["w0"]}),
    ],
)
def test_ineligible_not_fused(nodes, cands) -> None:
    assert _m(nodes, cands) == []


def test_shared_node_and_timeout_split(lumid_envs) -> None:
    saw = {"A": _step("A"), "B": _step("B", ("A",)), "C": _step("C", ("A", "B"))}
    assert _m(saw) == [("B", "C")]
    long = {
        "A": _step("A", timeout_s=1500),
        "B": _step("B", ("A",), timeout_s=1500),
        "C": _step("C", ("B",), timeout_s=1500),
    }
    g = RuntimeGraph(
        nodes=long, node_order=list(long), output_node_map={}, dsl_to_runtime={}
    )
    (plan,) = detect_python_chains(g, W)
    assert [c.members for c in FlowmeshRuntimeManager()._fit_chain(plan, g)] == [
        ("A", "B")
    ]
