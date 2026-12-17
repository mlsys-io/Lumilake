import json

import pytest

from lumilake_server.runtime.scripts import render

ENV = "LUMILAKE_MEMO_MOUNT"


@pytest.fixture
def pipe(task_runtime_path, tmp_path, monkeypatch):
    def build(name, **slots):
        mount = str(task_runtime_path)
        base = {"__OP_ID__": "O", "__MODULE__": "m", "__MOUNT__": mount}
        ns = {}
        exec(render.render(render.program(name), base | slots), ns)
        return ns["main"]

    def engine(items, whole):
        outs = ["s" + json.dumps(i) for i in items]
        if whole:
            return [{"output": [out, out + "+"]} for out in outs]
        return [{"output": outs, "validation_ok": [True] * len(outs)}]

    def run(plan, entries=None, reply=None, whole=False, seed=None, sampled=False):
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
            sent = look["items"]
            results["M"] = {"items": reply(sent) if reply else engine(sent, whole)}
        root = tmp_path / f"r{len(list(tmp_path.glob('r*')))}"
        for node, result in results.items():
            (root / node).mkdir(parents=True)
            (root / node / "results.json").write_text(json.dumps({"result": result}))
        nodes = json.dumps([{"node": "L"}, {"node": "M"}])
        merge = build("memo_merge", **slots | {"__PLAN__": nodes})
        return look, merge({node: str(root / node) for node in results})

    return run
