import json

import pytest

from lumilake_server.runtime.memo_types import MEMO_MOUNT_ENV
from lumilake_server.runtime.scripts import render


@pytest.fixture
def pipe(task_runtime_path, tmp_path, monkeypatch):
    def load_main(program_name, **slots):
        base_slots = {
            "__OP_ID__": "O",
            "__MODULE__": "m",
            "__MOUNT__": str(task_runtime_path),
        }
        namespace = {}
        source = render.render(render.program(program_name), base_slots | slots)
        exec(source, namespace)
        return namespace["main"]

    def engine(prompts, whole):
        outputs = ["s" + json.dumps(prompt) for prompt in prompts]
        if whole:
            return [{"output": [output, output + "+"]} for output in outputs]
        return [{"output": outputs, "validation_ok": [True] * len(outputs)}]

    def run(plan, entries=None, reply=None, whole=False, seed=None, sampled=False):
        monkeypatch.delenv(MEMO_MOUNT_ENV, raising=False)
        if entries is not None:
            view = tmp_path / "view"
            view.write_text(json.dumps({"fingerprint": {}, "entries": entries}))
            monkeypatch.setenv(MEMO_MOUNT_ENV, str(view))
        slots = {"__WHOLE__": json.dumps(whole), "__PLAN__": json.dumps(plan)}
        seed_slots = {"__SEED_ROLE__": "seed", "__CONFIG_SEED__": json.dumps(seed)}
        lookup_main = load_main(
            "memo_step", __SAMPLED__=json.dumps(sampled), **slots, **seed_slots
        )
        lookup = lookup_main({})
        results = {"L": {"value": lookup}}
        if lookup["items"]:
            sent = lookup["items"]
            results["M"] = {"items": reply(sent) if reply else engine(sent, whole)}
        root = tmp_path / f"r{len(list(tmp_path.glob('r*')))}"
        for node, result in results.items():
            (root / node).mkdir(parents=True)
            (root / node / "results.json").write_text(json.dumps({"result": result}))
        stages = json.dumps([{"node": "L"}, {"node": "M"}])
        merge_main = load_main("memo_merge", **slots | {"__PLAN__": stages})
        merged = merge_main({node: str(root / node) for node in results})
        return lookup, merged

    return run
