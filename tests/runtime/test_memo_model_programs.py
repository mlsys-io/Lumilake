import json

import pytest

from lumilake_server.runtime.scripts import render

ENV = "LUMILAKE_MEMO_MOUNT"


def lit(label, values, **more):
    return {"kind": "literal", "label": label, "values": values, **more}


@pytest.fixture
def pipe(task_runtime_path, tmp_path, monkeypatch):
    def build(name, **slots):
        mount = str(task_runtime_path)
        base = {"__OP_ID__": "O", "__MODULE__": "m", "__MOUNT__": mount}
        ns = {}
        exec(render.render(render.program(name), base | slots), ns)
        return ns["main"]

    def engine(items):
        return [{"output": [f"s{n}" + json.dumps(i) for n in (0, 1)]} for i in items]

    def run(plan, entries=None, reply=engine, whole=False, seed=None, sampled=False):
        monkeypatch.delenv(ENV, raising=False)
        if entries is not None:
            view = tmp_path / "view"
            view.write_text(json.dumps({"fingerprint": {}, "entries": entries}))
            monkeypatch.setenv(ENV, str(view))
        slots = {"__WHOLE__": json.dumps(whole), "__PLAN__": json.dumps(plan)}
        seeds = {"__SEED_ROLE__": "seed", "__CONFIG_SEED__": json.dumps(seed)}
        look = build("memo_step", __SAMPLED__=json.dumps(sampled), **slots, **seeds)({})
        results = {"L": {"value": look}}
        if look["items"]:
            results["M"] = {"items": reply(look["items"])}
        root = tmp_path / f"r{len(list(tmp_path.glob('r*')))}"
        for node, result in results.items():
            (root / node).mkdir(parents=True)
            (root / node / "results.json").write_text(json.dumps({"result": result}))
        nodes = json.dumps([{"node": "L"}, {"node": "M"}])
        merge = build("memo_merge", **slots | {"__PLAN__": nodes})
        return look, merge({node: str(root / node) for node in results})

    return run


def test_rows(pipe):
    plan = [lit("q", ["a", "b", "a", "a"]), lit("seed", [0, 1, 0, 1], role="seed")]
    look, cold = pipe(plan, {})
    sent = [(i["output"]["q"], i["seed"]) for i in look["items"]]
    assert sent == [("a", 0), ("b", 1), ("a", 1)]
    outs = [i["output"] for i in cold["items"]]
    keys = [r["key"] for r in cold["receipts"]]
    assert [i["index"] for i in cold["items"]] == [0, 1, 2, 3]
    assert outs[0] == outs[2] and len(outs[0]) == 2 and len({*map(str, outs)}) == 3
    assert keys[0] == keys[2] and len(set(keys)) == 3
    entries = {keys[0]: "X", keys[1]: None}
    look, warm = pipe(plan, entries)
    assert [i["output"] for i in warm["items"]] == ["X", None, "X", outs[3]]
    states = [r["disposition"] for r in warm["receipts"]]
    assert len(look["items"]) == 1 and states == ["served"] * 3 + ["computed"]
    look, hot = pipe(plan, entries | {keys[3]: ""})
    assert look["items"] == [] and hot["items"][3] == {"index": 3, "output": ""}
    assert hot["receipts"] == [{"key": k, "disposition": "served"} for k in keys]


def test_exclusion_and_missing_reply(pipe):
    plan = [lit("q", ["a", "b", "c", "d"])]
    bad = [{"output": "x", "validation_ok": [True, False]}, {"output": '{"_fail": 1}'}]
    bad += [{"output": None}, {"output": ""}]
    _, out = pipe(plan, {}, lambda items: bad)
    assert [i["output"] for i in out["items"]] == ["x", '{"_fail": 1}', None, ""]
    states = [r and r["disposition"] for r in out["receipts"]]
    assert states == [None, None, "computed", "computed"]
    with pytest.raises(ValueError, match="3 replies for 4 inputs"):
        pipe(plan, {}, lambda items: bad[:3])


def test_shapes(pipe):
    look, _ = pipe([lit("q", ["a", "b"]), lit("t", ["T"])], {})
    got = [i["output"] for i in look["items"]]
    assert got == [{"q": "a", "t": "T"}, {"q": "b", "t": "T"}]
    assert pipe([lit("q", []), lit("t", ["T"])], {})[1] == {"items": [], "receipts": []}
    for other in (lit("t", [1, 2, 3]), lit("s", [1], role="seed")):
        with pytest.raises(ValueError, match="rows"):
            pipe([lit("q", ["a", "b"]), other], {})
    for entries, sampled, rec in (({}, True, [None, None]), (None, False, None)):
        look, out = pipe([lit("q", ["a", "a"])], entries, sampled=sampled)
        assert len(look["items"]) == 2 and out.get("receipts") == rec


def test_whole(pipe):
    plan = [lit("p", ["p1", "p2"])]
    look, cold = pipe(plan, {}, whole=True, seed=7)
    (receipt,) = cold["receipts"]
    assert [i["output"] for i in look["items"]] == ["p1", "p2"]
    look, warm = pipe(plan, {receipt["key"]: cold["items"]}, whole=True, seed=7)
    assert look["items"] == [] and warm["items"] == cold["items"]
    assert warm["receipts"] == [receipt | {"disposition": "served"}]
    assert pipe([lit("p", [])], {}, whole=True)[1]["items"] == []
    with pytest.raises(ValueError, match="replies"):
        pipe(plan, {}, lambda items: items[:1], whole=True)
