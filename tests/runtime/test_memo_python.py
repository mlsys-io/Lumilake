import json

from lumilake_server import data_specs as ds
from lumilake_server.runtime import python_step
from lumilake_server.utils import lambda_runtime

PM = ds.PythonMode
FP = {"fingerprint": {"kind": "python_step", "semantic": "s"}, "entries": {}}
MK = '{"_fail": {"op": "x"}}'
L = lambda v: [{"kind": "literal", "values": v}]  # noqa: E731
M = [
    (PM.LIST, "def f(c):return [x+'!' for x in c[0]]", None, L(["a", "b"])),
    (PM.ALIGNED, "def f(c):return list(c[0])", None, L(["a", "b"])),
    (PM.EXPAND, "def f(r):return [r[0],r[0]]", None, L(["a", "b"])),
    (PM.REDUCE, "def f(rows):return len(rows)", "k", L([{"k": "a"}])),
]


def _run(path, code, mode=PM.ROW, plan=None, by=None):
    plan = plan or L(["a", "b"])
    fn = lambda_runtime.validate_source(code, seeded=len(plan) > 1)
    es = [ds.ColumnPlanEntry.model_validate(e) for e in plan]
    rf, eo = ds.ReduceOnFail.FAIL_GROUP, ds.ExpandOnEmpty.DROP
    src = python_step.wrapper_source("op", fn, code, es, rf, eo, mode, by)
    ns = {}
    exec(src.replace(python_step.TASK_RUNTIME_MOUNT, str(path)), ns)
    return ns["main"]


def _mount(tmp_path, monkeypatch, entries):
    v = tmp_path / "v.json"
    v.write_text(json.dumps(FP | {"entries": entries}))
    monkeypatch.setenv("LUMILAKE_MEMO_MOUNT", str(v))


def test_modes_and_row(task_runtime_path, tmp_path, monkeypatch):
    for mode, code, by, p1 in M:
        main = _run(task_runtime_path, code, mode, p1, by)
        monkeypatch.delenv("LUMILAKE_MEMO_MOUNT", raising=False)
        assert "receipts" not in main({})
        _mount(tmp_path, monkeypatch, {})
        cold = main({})
        key = cold["receipts"][0]["key"]
        assert cold["receipts"] == [{"key": key, "disposition": "computed"}]
        cached = [{"output": "S"} for _ in cold["items"]]
        _mount(tmp_path, monkeypatch, {key: cached})
        warm = main({})
        assert warm == {
            "items": cached,
            "receipts": [{"key": key, "disposition": "served"}],
        }
        other = L(["z"]) if mode is not PM.REDUCE else L([{"k": "z"}])
        rec = _run(task_runtime_path, code, mode, other, by)({})["receipts"][0]
        assert rec["disposition"] == "computed" and rec["key"] != key
    code = "def d(r,s):return None if r[0] is None else '%s:%s' % (r[0], s)\n"
    plan = L(["a", None, "", MK]) + [dict(L(["1", "2", "3", "4"])[0], role="seed")]
    main = _run(task_runtime_path, code, plan=plan)
    _mount(tmp_path, monkeypatch, {})
    k0, k1, k2 = (r["key"] for r in main({})["receipts"][:3])
    _mount(tmp_path, monkeypatch, {k0: "S", k1: None, k2: ""})
    warm = main({})
    assert [i["value"] for i in warm["items"]] == ["S", None, "", json.loads(MK)]
    assert warm["receipts"] == [
        {"key": k, "disposition": "served"} for k in (k0, k1, k2)
    ] + [None]
    alt = L(["z", None, "", MK]) + [plan[1]]
    assert _run(task_runtime_path, code, plan=alt)({})["receipts"][0]["key"] != k0
    v = _run(task_runtime_path, "def seed_for_row(r):return 1")
    assert "receipts" not in v({})
