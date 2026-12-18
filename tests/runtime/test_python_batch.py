from lumilake_server.runtime import python_batch as pb
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.data_specs import python_op as P
from tests.support.data_specs import runtime_op as R

G = pb.plan_python_batches
B = {"a0": P("a0"), "a1": P("a1")}
W = ["w0"]


def go(nodes, groups, ch=None, cands=None, gpu=(), fits=None, out=None):
    g = RuntimeGraph(
        nodes=dict(nodes), node_order=list(nodes), output_node_map=out or {}
    )
    c = cands or dict.fromkeys(nodes, W)
    return G(
        g, groups, ch or {}, worker_candidates=c, gpu_worker_ids=set(gpu), fits=fits
    )


def L(n, s, path="value.items.output", skip=True):
    kw = {"dependencies": [s], "skip_when_all_inputs_empty": skip}
    return R(
        n,
        "inference",
        "vllm",
        "m",
        {"type": "list", "node": s, "path": path},
        {},
        {},
        **kw,
    )


def test_widths():
    q = {f"q{i}": P(f"q{i}") for i in range(6)}
    assert [[len(u) for u in b.units] for b in go(q, [tuple(q)]).batches] == [
        [1, 1, 1, 1],
        [1, 1],
    ]
    c = {**B, "b0": P("b0", "a0"), "b1": P("b1", "a1")}
    got = go(c, [("b0", "b1")], {"b0": ("a0", "b0"), "b1": ("a1", "b1")})
    assert got.batches[0].units == (("a0", "b0"), ("a1", "b1"))
    f, fc = {}, {}
    for i in (0, 1):
        a, m, b, d = (f"{x}{i}" for x in "ambd")
        f |= {a: P(a), m: P(m, a), b: P(b, m), d: P(d, a, m, b)}
        fc[b] = (a, m, b, d)
    assert go(f, [("d0", "d1")], fc).declined["d0"] == "width 1 position"


def test_fit_vetoes_and_readers():
    q4 = {f"q{i}": P(f"q{i}") for i in range(4)}
    two = go(q4, [("q0", "q1", "q2", "q3")], fits=lambda u: len(u) <= 2)
    assert [len(b.units) for b in two.batches] == [2, 2]
    assert len(go(q4, [("q0", "q1")], fits=lambda u: False).declined) == 2
    big = {f"q{i}": P(f"q{i}", spec={"timeout_s": 1800}) for i in range(4)}
    assert len(go(big, [("q0", "q1", "q2", "q3")]).batches) == 2
    p = go({"q0": P("q0"), "q1": P("q1", spec={"code": "x" * 307200})}, [("q0", "q1")])
    assert not p.batches and set(p.declined.values()) == {"does not fit or cycles"}
    p = go(B, [("a0", "a1")])
    assert len(p.batches) == 1 and not p.declined
    p = go({**B, "l0": L("l0", "a0"), "l1": L("l1", "a1")}, [("a0", "a1")])
    assert len(p.batches) == 1
    bads = (
        {"condition": {"node": "a0"}},
        {"skip_when_all_inputs_empty": True},
        {"spec": {"cache": True}},
        {"spec": {"gpu": {"count": 1}}},
        {"spec": {"timeout_omitted": False}},
    )
    for bad in bads:
        p = go({k: P(k, **bad) for k in B}, [("a0", "a1")])
        assert not p.batches and p.declined["a0"] in {
            "public or condition",
            "ineligible python",
        }
    g3 = {f"a{i}": P(f"a{i}") for i in range(3)}
    cases = [
        ({**B, "a1": P("a1", spec={"image": "o"})}, {}, "profile"),
        ({**B, "z": L("z", "a0", "value.items")}, {}, "reader"),
        ({"a0": P("a0"), "a1": P("a1", "a0")}, {}, "cross-unit"),
        (B, {"out": {"a0": "o"}}, "public"),
        (B, {"cands": {"a0": W, "a1": ["w0", "w1"]}}, "shard"),
        (B, {"cands": {"a0": W}}, "placement"),
        (B, {"cands": {"a0": W, "a1": ["g0"]}, "gpu": {"g0"}}, "gpu worker"),
        (g3, {"ch": {"a1": ("a0", "a1")}}, "mixed"),
        ({**B, "l0": L("l0", "a0", skip=False), "l1": L("l1", "a1")}, {}, "reader"),
    ]
    for nodes, kw, why in cases:
        gs = [("a0", "a1", "a2")] if "a2" in nodes else [("a0", "a1")]
        plan = go(nodes, gs, **kw)
        assert not plan.batches and any(why in v for v in plan.declined.values())
    u = {**B, "u0": P("u0", "a0", "a1", "a0"), "u1": P("u1", "a0", "a1", "a0")}
    assert go(u, [("a0", "a1")]).batches
    w = {
        **B,
        "u0": P(
            "u0", "a0", spec={"plan": [{"kind": "stage", "node": "a0", "whole": True}]}
        ),
        "u1": P("u1", "a1"),
    }
    assert go(w, [("a0", "a1")]).declined["a0"] == "unsupported reader"
    g = RuntimeGraph(nodes=B, node_order=list(B))
    before, chain = g.serialize(), {"a1": ("a0", "a1")}
    G(
        g,
        [("a0", "a1")],
        chain,
        worker_candidates=dict.fromkeys(B, W),
        gpu_worker_ids=set(),
    )
    assert g.serialize() == before and chain == {"a1": ("a0", "a1")}

    ps, code = pb.python_step, "def f(x): return [x[0]]\n"
    r0, t0 = P("r0", "a0", spec={"code": code}).data_spec, P("t0", "r0").data_spec
    base = ps.chain_source(
        [(n, ps.step_code(n, d, d.plan)) for n, d in (("r0", r0), ("t0", t0))]
    )
    code += "#" * (ps.MAX_CHAIN_CODE_BYTES - len(base) - 4)
    n = {
        **B,
        **{k: P(k, a, spec={"code": code}) for k, a in (("r0", "a0"), ("r1", "a1"))},
    }
    n |= {"t0": P("t0", "r0"), "t1": P("t1", "r1")}
    p = go(n, [("a0", "a1")], {"t0": ("r0", "t0"), "t1": ("r1", "t1")})
    assert not p.batches and p.declined["a0"] == "does not fit or cycles"
