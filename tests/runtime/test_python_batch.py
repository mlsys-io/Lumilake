import pytest

from lumilake_server.runtime import python_batch
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.data_specs import python_op, runtime_op

PLAN = python_batch.plan_python_batches
W0 = ["w0"]


def _g(nodes, groups, chains=None, cands=None, gpu=(), fits=None, outputs=None):
    graph = RuntimeGraph(
        nodes=nodes, node_order=list(nodes), output_node_map=outputs or {}
    )
    cands = cands if cands is not None else dict.fromkeys(nodes, W0)
    return PLAN(
        graph,
        groups,
        chains or {},
        worker_candidates=cands,
        gpu_worker_ids=set(gpu),
        fits=fits,
    )


def _list_reader(node, source, path="value.items.output", skip=True):
    spec = {"type": "list", "node": source, "path": path}
    return runtime_op(
        node,
        "inference",
        "vllm",
        "m",
        spec,
        {},
        {},
        dependencies=[source],
        skip_when_all_inputs_empty=skip,
    )


def test_groups_widths_and_declines():
    singles = {f"q{i}": python_op(f"q{i}") for i in range(6)}
    p = _g(singles, [tuple(singles)])
    assert [b.units for b in p.batches] == [
        (("q0",), ("q1",), ("q2",), ("q3",)),
        (("q4",), ("q5",)),
    ]
    chain = {"a0": python_op("a0"), "b0": python_op("b0", "a0")}
    chain |= {"a1": python_op("a1"), "b1": python_op("b1", "a1")}
    p = _g(chain, [("b0", "b1")], chains={"b0": ("a0", "b0"), "b1": ("a1", "b1")})
    assert [b.units for b in p.batches] == [(("a0", "b0"), ("a1", "b1"))]
    four = {
        "a0": python_op("a0"),
        "m0": python_op("m0", "a0"),
        "b0": python_op("b0", "m0"),
        "d0": python_op("d0", "a0", "m0", "b0"),
        "a1": python_op("a1"),
        "m1": python_op("m1", "a1"),
        "b1": python_op("b1", "m1"),
        "d1": python_op("d1", "a1", "m1", "b1"),
    }
    fc = {"b0": ("a0", "m0", "b0", "d0"), "b1": ("a1", "m1", "b1", "d1")}
    p = _g(four, [("d0", "d1")], chains=fc)
    assert p.batches == () and p.declined["d0"] == "width 1 position"


def test_fit_limits_and_fallback():
    nodes = {f"q{i}": python_op(f"q{i}") for i in range(4)}
    p = _g(nodes, [("q0", "q1", "q2", "q3")], fits=lambda units: len(units) <= 2)
    assert [b.units for b in p.batches] == [(("q0",), ("q1",)), (("q2",), ("q3",))]
    p = _g(nodes, [("q0", "q1")], fits=lambda units: False)
    assert p.batches == () and len(p.declined) == 2
    big = {f"q{i}": python_op(f"q{i}", spec={"timeout_s": 1800}) for i in range(4)}
    assert [b.units for b in _g(big, [("q0", "q1", "q2", "q3")]).batches] == [
        (("q0",), ("q1",)),
        (("q2",), ("q3",)),
    ]
    huge = {"q0": python_op("q0"), "q1": python_op("q1", spec={"code": "x" * 307200})}
    p = _g(huge, [("q0", "q1")])
    assert p.batches == () and set(p.declined.values()) == {"does not fit or cycles"}


@pytest.mark.parametrize(
    "bad,reason",
    [
        ({"condition": {"node": "a0"}}, "public or condition"),
        ({"skip_when_all_inputs_empty": True}, "ineligible python"),
        ({"spec": {"cache": True}}, "ineligible python"),
        ({"spec": {"gpu": {"count": 1}}}, "ineligible python"),
        ({"spec": {"timeout_omitted": False}}, "ineligible python"),
    ],
)
def test_member_vetoes(bad, reason):
    nodes = {"a0": python_op("a0", **bad), "a1": python_op("a1", **bad)}
    p = _g(nodes, [("a0", "a1")])
    assert p.batches == () and p.declined["a0"] == reason


def test_closure_and_placement_vetoes():
    base = {"a0": python_op("a0"), "a1": python_op("a1")}
    p = _g(base, [("a0", "a1")])
    assert len(p.batches) == 1 and p.declined == {}
    prof = {**base, "a1": python_op("a1", spec={"image": "other"})}
    assert _g(prof, [("a0", "a1")]).declined["a0"] == "profile mismatch"
    bad_reader = {**base, "z": _list_reader("z", "a0", path="value.items")}
    assert _g(bad_reader, [("a0", "a1")]).declined["a0"] == "unsupported reader"
    inner = {**base, "u0": python_op("u0", "a0"), "u1": python_op("u1", "a1")}
    assert _g(inner, [("a0", "a1")]).batches
    dep = {"a0": python_op("a0"), "a1": python_op("a1", "a0")}
    assert _g(dep, [("a0", "a1")]).declined["a0"] == "cross-unit dependency"
    assert _g(base, [("a0", "a1")], outputs={"a0": "out"}).declined["a0"] == (
        "public or condition"
    )
    assert _g(base, [("a0", "a1")], cands={"a0": W0, "a1": ["w0", "w1"]}).declined == {
        "*": "shard intent or ambiguous placement"
    }
    assert (
        _g(base, [("a0", "a1")], cands={"a0": W0}).declined["a0"] == "unknown placement"
    )
    gpu = _g(base, [("a0", "a1")], cands={"a0": W0, "a1": ["g0"]}, gpu={"g0"})
    assert gpu.declined["a0"] == "gpu worker python"
    mixed = {"a0": python_op("a0"), "a1": python_op("a1"), "a2": python_op("a2")}
    assert (
        _g(mixed, [("a0", "a1", "a2")], chains={"a1": ("a0", "a1")}).declined["a0"]
        == "mixed unit length"
    )


def test_reader_support_and_plan_isolation():
    producer = {"a0": python_op("a0"), "a1": python_op("a1")}
    ok = {
        **producer,
        "llm0": _list_reader("llm0", "a0"),
        "llm1": _list_reader("llm1", "a1"),
    }
    assert len(_g(ok, [("a0", "a1")]).batches) == 1
    no_skip = {
        **producer,
        "llm0": _list_reader("llm0", "a0", skip=False),
        "llm1": _list_reader("llm1", "a1"),
    }
    assert _g(no_skip, [("a0", "a1")]).declined["a0"] == "unsupported reader"
    both = {**producer, "u0": python_op("u0", "a0", "a1")}
    assert _g(both, [("a0", "a1")]).declined["a0"] == "unsupported reader"
    graph = RuntimeGraph(nodes=producer, node_order=list(producer))
    before = graph.serialize()
    chain = {"a1": ("a0", "a1")}
    PLAN(
        graph,
        [("a0", "a1")],
        chain,
        worker_candidates=dict.fromkeys(producer, W0),
        gpu_worker_ids=set(),
    )
    assert graph.serialize() == before and chain == {"a1": ("a0", "a1")}
