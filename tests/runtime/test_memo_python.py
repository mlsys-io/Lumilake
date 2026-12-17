import json

import pytest

from lumilake_server import data_specs as ds
from lumilake_server.runtime import join_step, python_step

PM, RM = ds.PythonMode, python_step.TASK_RUNTIME_MOUNT
RF, EO = ds.ReduceOnFail.FAIL_GROUP, ds.ExpandOnEmpty.DROP
FP = {"fingerprint": {"kind": "python_step", "semantic": "s"}, "entries": {}}
MK = '{"_fail": {"op": "x"}}'
EL, EV = '{"fingerprint":{},"entries":[]}', '{"fingerprint":{},"entries":{}}'
C0, C1 = "def f(c):return list(c[0])", "def f(r):return [r[0]]"
C2 = "def f(rows):return len(rows)"
JD = ds.JoinDescription.model_validate(
    {"node": "J", "by": ["k"], "inputs": [0, 1], "attach": []}
)


def L(v):
    return [{"kind": "literal", "values": v}]


def _run(path, plan, kind="", code=None, mode=PM.ROW, by=None, fn="f"):
    es = [ds.ColumnPlanEntry.model_validate(e) for e in plan]
    if code:
        s = python_step.wrapper_source("op", fn, code, es, RF, EO, mode, by)
    elif kind == "parse":
        s = python_step.parse_source("P", es, ds.ParseSpec())
    elif kind == "join":
        s = join_step.join_source("J", JD, es, RM)
    else:
        s = python_step.pairs_source("R", es)
    ns = {}
    exec(s.replace(RM, str(path)), ns)
    return ns["main"]


def _mount(tmp_path, monkeypatch, entries):
    v = tmp_path / "v.json"
    v.write_text(json.dumps(FP | {"entries": entries}))
    monkeypatch.setenv("LUMILAKE_MEMO_MOUNT", str(v))


def _key(m):
    return m({})["receipts"][0]["key"]


def _seeded(v):
    return L(["a"]) + [{"kind": "literal", "values": [v], "role": "seed"}]


J1 = L([{"k": "a", "x": 1}]) + L([{"k": "a", "y": 2}])
J2 = L([{"k": "a", "x": 9}]) + L([{"k": "a", "y": 2}])
P1 = L(["q"]) + L(["c"])
CASES = [
    ("list", PM.LIST, None, L(["a", "b"]), L(["z"]), C0),
    ("aligned", PM.ALIGNED, None, L(["a", "b"]), L(["z"]), C0),
    ("expand", PM.EXPAND, None, L(["a", "b"]), L(["z"]), C1),
    ("reduce", PM.REDUCE, "k", L([{"k": "a"}]), L([{"k": "z"}]), C2),
    ("parse", None, None, L([{"a": 1}]), L([{"a": 2}]), None),
    ("join", None, None, J1, J2, None),
    ("pairs", None, None, P1, L(["q2"]) + L(["c"]), None),
]


@pytest.mark.parametrize("kind,mode,by,p,alt,code", CASES)
def test_calls(task_runtime_path, tmp_path, monkeypatch, kind, mode, by, p, alt, code):
    monkeypatch.delenv("LUMILAKE_MEMO_MOUNT", raising=False)
    m = _run(task_runtime_path, p, kind, code, mode, by)
    assert "receipts" not in m({})
    _mount(tmp_path, monkeypatch, {})
    k = _key(m)
    assert m({})["receipts"] == [{"key": k, "disposition": "computed"}]
    _mount(tmp_path, monkeypatch, {k: [{"output": "S"}]})
    assert m({}) == {
        "items": [{"output": "S"}],
        "receipts": [{"key": k, "disposition": "served"}],
    }
    assert _key(_run(task_runtime_path, alt, kind, code, mode, by)) != k
    seed = _run(
        task_runtime_path,
        L(["a"]),
        code="def seed_for_row(r):return 1",
        fn="seed_for_row",
    )
    assert "receipts" not in seed({})


@pytest.mark.parametrize("kind", ["unset", "missing", "bad", "arr", "el", "empty"])
def test_fallback(task_runtime_path, tmp_path, monkeypatch, kind):
    monkeypatch.delenv("LUMILAKE_MEMO_MOUNT", raising=False)
    m = _run(task_runtime_path, L(["a"]), code="def f(r):return r[0]")
    base = m({})
    body = {"bad": "{", "arr": "[]", "el": EL, "empty": EV}.get(kind)
    if kind == "missing":
        monkeypatch.setenv("LUMILAKE_MEMO_MOUNT", str(tmp_path / "gone"))
    elif body:
        p = tmp_path / "r.json"
        p.write_text(body)
        monkeypatch.setenv("LUMILAKE_MEMO_MOUNT", str(p))
    out = m({})
    assert out["items"] == base["items"]
    assert len(out.get("receipts", [])) == (kind == "empty")


def test_edges(task_runtime_path, tmp_path, monkeypatch):
    c = "def d(r,s):return None if r[0] is None else '%s:%s' % (r[0], s)\n"
    s = [{"kind": "literal", "values": ["1", "2", "3", "4"], "role": "seed"}]
    m = _run(task_runtime_path, L(["a", None, "", MK]) + s, code=c, fn="d")
    _mount(tmp_path, monkeypatch, {})
    ks = [r["key"] for r in m({})["receipts"][:3]]
    _mount(tmp_path, monkeypatch, {ks[0]: "S", ks[1]: None, ks[2]: ""})
    w = m({})
    assert [i["value"] for i in w["items"]] == ["S", None, "", json.loads(MK)]
    assert w["receipts"] == [{"key": k, "disposition": "served"} for k in ks] + [None]
    assert (
        _key(_run(task_runtime_path, L(["z", None, "", MK]) + [s[0]], code=c, fn="d"))
        != ks[0]
    )
    assert _key(
        _run(task_runtime_path, _seeded(0), code="def f(r,s):return r[0]")
    ) != _key(_run(task_runtime_path, _seeded(1), code="def f(r,s):return r[0]"))
    fc = "def f(r):return r[0]"
    assert _key(_run(task_runtime_path, L([{"a": 1, "b": 2}]), code=fc)) != _key(
        _run(task_runtime_path, L([{"b": 2, "a": 1}]), code=fc)
    )
    sur = _run(task_runtime_path, L(["\ud800"]), code="def f(r):return 'ok'")
    monkeypatch.delenv("LUMILAKE_MEMO_MOUNT", raising=False)
    base = {"items": [{"output": "ok", "value": "ok"}]}
    assert sur({}) == base
    _mount(tmp_path, monkeypatch, {})
    assert sur({}) == base | {"receipts": [None]}
