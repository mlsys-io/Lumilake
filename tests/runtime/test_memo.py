"""Fingerprints, keys, encoding and admission."""

import re
from typing import Any

import pytest
from pydantic import ValidationError

from lumilake_server.parser.native import read_native_payload as N
from lumilake_server.runtime import memo
from lumilake_server.runtime.memo import ReuseIneligible as R
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder as B
from tests.support.data_specs import runtime_op as ro
from tests.support.workflows import compile_yaml as Y

V, IMG, C = "1.0", "sha256:" + "a" * 64, "b" * 40
P = (("up", "value.items.value"),)
COL = {"label": "t", "node": "up", "path": "value.items.value"}
CHAT = {"type": "dataframe", "columns": [COL], "messages": []}
COMP = {"type": "list", "node": "up", "path": "value.items.value"}
GT = {"type": "graph_template", "template": {"name": "t", "options": {"format": {}}}}
NEST = dict(CHAT, columns=[{"label": "x", "data": {"type": "list", "items": [["x"]]}}])


def M(spec: Any, rev=C, ident="m", inf=None, eng=2048, deps=("up",)):
    src = {"source": {"identifier": ident, "revision": rev}}
    src["vllm"] = {"max_model_len": eng}
    raw = inf or {"temperature": 0.5}
    return ro("m", "inference", "vllm", "m", spec, src, raw, dependencies=deps)


def Pn(data: Any = None):
    return ro("p", "python", "python", "", data or {"fn_name": "f"}, {}, {})


def test_admission_and_fingerprints() -> None:
    N, U, K = None, R.UNAVAILABLE_VERSION, R.KEYED_SEED
    F, T = R.UNSUPPORTED_INPUT, R.RETRIEVAL
    rows = [
        (Pn(), N, IMG, P, True, U),
        (Pn(), V, IMG, P, False, R.DISABLED),
        (Pn(), "dev", IMG, P, True, U),
        (M(CHAT), "dev", IMG, P, True, U),
        (Pn({"fn_name": "seed_for_row"}), V, IMG, P, True, K),
        (ro("r", "data_retrieval", "lumid", "m", {}, {}, {}), V, IMG, P, True, T),
        (ro("r", "api", "api", "m", {}, {}, {}), V, IMG, P, True, R.API),
        (M(CHAT, inf={"seed": 1}), V, IMG, P, True, N),
        (M(CHAT), "unknown", IMG, P, True, U),
        (M(CHAT), V, "sha256:bad", P, True, U),
        (M(CHAT, rev="main"), V, IMG, P, True, R.UNPINNED),
        (M(GT), V, IMG, P, True, R.AGGREGATE),
        (M(CHAT, inf={"temperature": 0}), V, IMG, P, True, N),
        (M(CHAT, inf={"num_beams": 2}), V, IMG, P, True, N),
        (M(CHAT | {"seeds": [1, N]}, inf={"seed": 1}), V, IMG, P, True, N),
        (M(CHAT | {"seeds": [1, 0]}, inf={"seed": 1}), V, IMG, P, True, N),
        (M(NEST, inf={"seed": 1}), V, IMG, P, True, F),
        (M(CHAT, inf={"seed": 1}), V, IMG, (), True, F),
        (M(COMP, inf={"seed": 1}), V, IMG, P, True, N),
        (M(COMP, inf={"seed": 1}), V, IMG, (), True, F),
    ]
    for node, ver, img, proven, reuse, want in rows:
        assert memo.eligibility(node, reuse, ver, img, proven) is want
    assert memo.fingerprint(Pn(), "dev", IMG) is U
    assert memo.fingerprint(M(CHAT), "dev", IMG) is U
    good = memo.UnitReceipt(key="x", disposition=memo.ReuseDisposition.SERVED)
    assert good.disposition is memo.ReuseDisposition.SERVED
    with pytest.raises(ValidationError):
        memo.UnitReceipt.model_validate({"key": "x", "disposition": "banana"})
    fp = memo.MemoFingerprint(
        kind=memo.MemoKind.PYTHON, runtime_version=V, image_digest=IMG, semantic="s"
    )
    assert memo.encode({"b": 1, "a": N}) == '{"b":1,"a":null}'
    assert memo.encode({"a": 1, "b": 2}) != memo.encode({"b": 2, "a": 1})
    assert memo.unit_key(fp, {"x": 1}) != memo.unit_key(fp, {"x": 2})
    assert re.fullmatch(memo.IMAGE_DIGEST, IMG)
    with pytest.raises(ValueError):
        memo.encode({"x": float("nan")})
    with pytest.raises(ValidationError):
        memo.MemoFingerprint.model_validate(fp.model_dump() | {"image_digest": "x"})
    seeded = {"temperature": 0.5, "seed": 1}
    first = memo.fingerprint(M(CHAT, inf=seeded), V, IMG, P)
    ren = M(CHAT | {"columns": [COL | {"node": "up2"}]}, inf=seeded, deps=("up2",))
    assert first == memo.fingerprint(ren, V, IMG, (("up2", "value.items.value"),))
    msg = [{"role": "user", "content": "y"}]
    ch = [
        M(CHAT, rev="c" * 40, inf=seeded),
        M(CHAT, ident="o", inf=seeded),
        M(CHAT, eng=8192, inf=seeded),
        M(CHAT, inf={"temperature": 0.7, "seed": 1}),
        M(CHAT, inf={"temperature": 0.5, "seed": 1, "n": 2}),
        M(CHAT | {"messages": msg}, inf=seeded),
        M(COMP, inf={"temperature": 0.5, "seed": 1}),
    ]
    fps = [memo.fingerprint(x, V, IMG, P) for x in ch]
    assert all(isinstance(x, memo.MemoFingerprint) for x in fps)
    assert all(x != first for x in fps)
    moved = M(CHAT | {"columns": [COL | {"path": "x"}]}, inf=seeded)
    moved_fp = memo.fingerprint(moved, V, IMG, (("up", "x"),))
    assert isinstance(moved_fp, memo.MemoFingerprint) and moved_fp != first
    assert memo.fingerprint(M(GT, inf=seeded), V, IMG, P) is R.AGGREGATE
    d: dict[str, Any] = {"fn_name": "f", "code": "x", "mode": "row"}
    d |= {
        "parse": {"format": "json"},
        "plan": [{"kind": "stage", "node": "a", "path": "p"}],
    }
    pf = memo.fingerprint(Pn(d), V, IMG)
    same = dict(d, plan=[{"kind": "stage", "node": "b", "path": "p"}])
    assert memo.fingerprint(Pn(same), V, IMG) == pf
    bad: list[dict[str, Any]] = [
        {"mode": "list"},
        {"code": "y"},
        {"fn_name": "g"},
        {"parse": {"format": "regex", "pattern": "(?P<x>x)"}},
        {"plan": []},
    ]
    for c in bad:
        assert memo.fingerprint(Pn(d | c), V, IMG) != pf


def test_parsed_to_dispatched_matrix() -> None:
    b = lambda w, i=IMG: B(worker_image_digest=i).build(Y(w)).nodes  # noqa: E731
    c = "config: &c {model: m, temperature: 0}, revision: &r " + C
    y = "reuse: true\nops:\n- {id: D, op: DataOp, data: [a]}\n"
    y += "- {id: L, op: LambdaOp, inputs: [D], fn_name: f, code: 'def f(a,s):pass',\n"
    y += "   seed: {key: {node: D, path: items.output}}}\n"
    y += f"- {{id: G, op: LLMCompletionOp, prompt: D, {c}}}\n"
    y += "- {id: U, op: LLMCompletionOp, prompt: L, config: *c, revision: *r}\n"
    y += "- {id: O, op: LambdaOp, inputs: [D], fn_name: g, code: 'def g(a): a',\n"
    y += "   reuse: false}\n"
    ns = b(y)
    ms = {n.memo for n in ns.values()}
    assert sum(type(m) is memo.MemoFingerprint for m in ms) == 2
    for tag in ("first", "second"):
        z = "reuse: true\nops:\n- {id: D, op: DataOp, data: [a]}\n"
        z += "- {id: L, op: LambdaOp, inputs: [D], fn_name: f, code: 'def f(a): a',\n"
        z += f"   image: custom:{tag}}}\n"
        assert [n.memo for n in b(z).values() if "lambda" in n.node_id] == [
            R.UNAVAILABLE_VERSION
        ]
    assert ms >= {R.DISABLED, R.KEYED_SEED, R.UNSUPPORTED_INPUT}
    x = next(n for n in ns.values() if type(n.memo) is memo.MemoFingerprint)
    op = x.node_id.removesuffix("__memo")
    assert ns[op + "__infer"].model_spec["source"]["revision"] == C
    assert "revision" not in ns[op + "__infer"].inference_spec
    assert b(y, None)[op].memo is R.UNAVAILABLE_VERSION
    assert b(y.replace("true", "false"))[op].memo is R.DISABLED
    assert b(y.replace("model: m", "model: q"))[op].memo != x.memo
    s = Y(y).graph.serialize()
    assert sum(v.get("reuse") is False for v in s.values()) == 1
    assert N({"graph": s, "reuse": True}, "w").reuse and not N({"graph": s}, "w").reuse
    assert list(N({"reuse": {"_id": "reuse", "_op": "DataOp"}}, "w").graph) == ["reuse"]
