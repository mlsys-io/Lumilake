import json

import pytest

from lumilake_server.runtime.memo_types import MEMO_MOUNT_ENV
from lumilake_server.runtime.scripts import render
from tests.support.task_runtime import exec_main


@pytest.fixture
def mount(tmp_path, monkeypatch):
    def put(view):
        monkeypatch.delenv(MEMO_MOUNT_ENV, raising=False)
        if view is not None:
            view_file = tmp_path / "v.json"
            if view is not False:
                text = (
                    view
                    if isinstance(view, str)
                    else json.dumps({"fingerprint": {}, "entries": view})
                )
                view_file.write_text(text)
            monkeypatch.setenv(MEMO_MOUNT_ENV, str(view_file))

    return put


@pytest.fixture
def pipe(task_runtime_path, tmp_path, monkeypatch, mount):
    def load_main(program_name, **slots):
        base_slots = {
            "__OP_ID__": "O",
            "__MODULE__": "m",
            "__MOUNT__": str(task_runtime_path),
        }
        source = render.render(render.program(program_name), base_slots | slots)
        return exec_main(source, task_runtime_path)

    def engine(prompts, whole):
        outputs = ["s" + json.dumps(prompt) for prompt in prompts]
        if whole:
            return [{"output": [output, output + "+"]} for output in outputs]
        return [{"output": outputs, "validation_ok": [True] * len(outputs)}]

    def run(
        plan,
        entries=None,
        reply=None,
        whole=False,
        seed=None,
        sampled=False,
        upstream=None,
    ):
        mount(entries)
        slots = {"__WHOLE__": json.dumps(whole), "__PLAN__": json.dumps(plan)}
        seed_slots = {"__SEED_ROLE__": "seed", "__CONFIG_SEED__": json.dumps(seed)}
        lookup_main = load_main(
            "memo_step", __SAMPLED__=json.dumps(sampled), **slots, **seed_slots
        )
        results = dict(upstream or {})
        root = tmp_path / f"r{len(list(tmp_path.glob('r*')))}"
        paths = {node: (root / node).as_posix() for node in results}
        for node, result in results.items():
            (root / node).mkdir(parents=True)
            (root / node / "results.json").write_text(json.dumps({"result": result}))
        lookup = lookup_main(dict(paths))
        results["L"] = {"value": lookup}
        paths["L"] = (root / "L").as_posix()
        if lookup["items"]:
            sent = lookup["items"]
            results["M"] = {"items": reply(sent) if reply else engine(sent, whole)}
            paths["M"] = (root / "M").as_posix()
        for node, result in results.items():
            (root / node).mkdir(parents=True, exist_ok=True)
            (root / node / "results.json").write_text(json.dumps({"result": result}))
        stages = json.dumps([{"node": "L"}, {"node": "M"}])
        merge_main = load_main("memo_merge", **slots | {"__PLAN__": stages})
        merged = merge_main(paths)
        return lookup, merged

    return run
