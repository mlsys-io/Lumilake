import json

import pytest

from lumilake_server import data_specs as ds
from lumilake_server.runtime import join_step, python_step

MOUNT, ENV, PM = python_step.TASK_RUNTIME_MOUNT, "LUMILAKE_MEMO_MOUNT", ds.PythonMode
VIEW = '{"fingerprint": {}, "entries": %s}'
MARKER = {"_fail": {"op": "x"}}
COLUMNS_FN = "def f(c):return list(c[0])"
ROWS_FN = "def f(rows):return len(rows)"
FAIL, DROP = ds.ReduceOnFail.FAIL_GROUP, ds.ExpandOnEmpty.DROP
JOIN = ds.JoinDescription(node="J", by=["k"], inputs=[0, 1], attach=[])


def lit(*cols, seed=None):
    es = [{"kind": "literal", "values": c} for c in cols]
    return es + ([{"kind": "literal", "values": seed, "role": "seed"}] if seed else [])


@pytest.fixture
def build(task_runtime_path):
    def run(plan, kind="", code=None, mode=PM.ROW, by=None):
        es = [ds.ColumnPlanEntry.model_validate(e) for e in plan]
        if code:
            fn = code[4 : code.index("(")]
            src = python_step.wrapper_source("op", fn, code, es, FAIL, DROP, mode, by)
        else:
            src = {
                "parse": lambda: python_step.parse_source("P", es, ds.ParseSpec()),
                "join": lambda: join_step.join_source("J", JOIN, es, MOUNT),
                "pairs": lambda: python_step.pairs_source("R", es),
            }[kind]()
        ns = {}
        exec(src.replace(MOUNT, str(task_runtime_path)), ns)
        return ns["main"]

    return run


@pytest.fixture
def mount(tmp_path, monkeypatch):
    def put(view):
        monkeypatch.delenv(ENV, raising=False)
        if view is not None:
            p = tmp_path / "v.json"
            if view is not False:
                p.write_text(view if isinstance(view, str) else VIEW % json.dumps(view))
            monkeypatch.setenv(ENV, str(p))

    return put


def key_of(main):
    return main({})["receipts"][0]["key"]


AB, Z = lit(["a", "b"]), lit(["z"])
JOIN_A = lit([{"k": "a", "x": 1}], [{"k": "a", "y": 2}])
JOIN_B = lit([{"k": "a", "x": 9}], [{"k": "a", "y": 2}])
CASES = [
    ("list", PM.LIST, None, AB, Z, COLUMNS_FN),
    ("aligned", PM.ALIGNED, None, AB, Z, COLUMNS_FN),
    ("expand", PM.EXPAND, None, AB, Z, "def f(r):return [r[0]]"),
    ("reduce", PM.REDUCE, "k", lit([{"k": "a"}]), lit([{"k": "z"}]), ROWS_FN),
    ("parse", None, None, lit([{"a": 1}]), lit([{"a": 2}]), None),
    ("join", None, None, JOIN_A, JOIN_B, None),
    ("pairs", None, None, lit(["q"], ["c"]), lit(["q2"], ["c"]), None),
]


@pytest.mark.parametrize("kind,mode,by,plan,alt,code", CASES)
def test_calls(build, mount, kind, mode, by, plan, alt, code):
    mount(None)
    main = build(plan, kind, code, mode, by)
    assert "receipts" not in main({})
    mount({})
    cold = main({})["receipts"]
    key = cold[0]["key"]
    assert cold == [{"key": key, "disposition": "computed"}]
    mount({key: [{"output": "S"}]})
    served = [{"key": key, "disposition": "served"}]
    assert main({}) == {"items": [{"output": "S"}], "receipts": served}
    miss = build(alt, kind, code, mode, by)({})["receipts"][0]
    assert miss["key"] != key and miss["disposition"] == "computed"


@pytest.mark.parametrize("view", [None, False, "{", "[]", VIEW % "[]", {}])
def test_fallback(build, mount, view):
    mount(None)
    main = build(lit(["a"]), code="def f(r):return r[0]")
    base = main({})
    mount(view)
    out = main({})
    assert out["items"] == base["items"]
    assert ("receipts" in out) == (view == {})


def test_rows(build, mount):
    code = "def f(r,s):return None if r[0] is None else '%s:%s' % (r[0], s)"
    rows = ["a", None, "", json.dumps(MARKER)]
    main = build(lit(rows, seed=list("1234")), code=code)
    mount({})
    keys = [r["key"] for r in main({})["receipts"][:3]]
    mount(dict(zip(keys, ["S", None, ""])))
    warm = main({})
    assert [i["value"] for i in warm["items"]] == ["S", None, "", MARKER]
    served = [{"key": k, "disposition": "served"} for k in keys]
    assert warm["receipts"] == served + [None]
    other = build(lit(["z", *rows[1:]], seed=list("1234")), code=code)
    assert key_of(other) != keys[0]
    seeded = "def f(r,s):return r[0]"
    assert len({key_of(build(lit(["a"], seed=[s]), code=seeded)) for s in (0, 1)}) == 2
    ordered = [{"a": 1, "b": 2}, {"b": 2, "a": 1}]
    assert len({key_of(build(lit([d]), code=COLUMNS_FN)) for d in ordered}) == 2
    assert "receipts" not in build(lit(["a"]), code="def seed_for_row(r):return 1")({})
    sur = build(lit(["\ud800"]), code="def f(r):return 'ok'")
    for view, extra in ((None, {}), ({}, {"receipts": [None]})):
        mount(view)
        assert sur({}) == {"items": [{"output": "ok", "value": "ok"}]} | extra
