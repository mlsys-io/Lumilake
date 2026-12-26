import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from flowmesh.models.result import DataRetrievalItem

from lumilake_server import data_specs as ds
from lumilake_server.runtime import join_step, lambda_task_helpers, python_step
from tests.support.task_runtime import exec_main

MODE = ds.PythonMode
VIEW = '{"fingerprint": {}, "entries": %s}'
MARKER = {"_fail": {"op": "x"}}
COLUMNS_FN = "def f(c):return list(c[0])"
ROWS_FN = "def f(rows):return len(rows)"
ON_FAIL = ds.ReduceOnFail.FAIL_GROUP
ON_EMPTY = ds.ExpandOnEmpty.DROP
JOIN = ds.JoinDescription(node="J", by=["k"], inputs=[0, 1], attach=[])
Main = Callable[..., dict[str, Any]]
Plan = list[dict[str, Any]]
Builder = Callable[..., Main]
Put = Callable[[Any], None]


def literal_plan(*columns: Any, seed: Any = None) -> Plan:
    entries: Plan = [{"kind": "literal", "values": column} for column in columns]
    if seed:
        entries.append({"kind": "literal", "values": seed, "role": "seed"})
    return entries


@pytest.fixture
def build(task_runtime_path: Path) -> Builder:
    mount = python_step.TASK_RUNTIME_MOUNT

    def build_main(
        plan: Plan,
        kind: str = "",
        code: str | None = None,
        mode: ds.PythonMode = MODE.ROW,
        by: str | None = None,
    ) -> Main:
        entries = [ds.ColumnPlanEntry.model_validate(entry) for entry in plan]
        if code:
            function_name = code[4 : code.index("(")]
            source = python_step.wrapper_source(
                "op", function_name, code, entries, ON_FAIL, ON_EMPTY, mode, by
            )
        elif kind == "parse":
            source = python_step.parse_source("P", entries, ds.ParseSpec())
        elif kind == "join":
            source = join_step.join_source("J", JOIN, entries, mount)
        elif kind == "pairs":
            source = python_step.pairs_source("R", entries)
        else:
            raise ValueError(f"unknown step kind {kind!r}")
        return exec_main(source, task_runtime_path)

    return build_main


def key_of(main: Main) -> str:
    return main({})["receipts"][0]["key"]


PLAN_AB = literal_plan(["a", "b"])
PLAN_Z = literal_plan(["z"])
JOIN_PLAN = literal_plan([{"k": "a", "x": 1}], [{"k": "a", "y": 2}])
JOIN_PLAN_CHANGED = literal_plan([{"k": "a", "x": 9}], [{"k": "a", "y": 2}])
CASES = [
    ("list", MODE.LIST, None, PLAN_AB, PLAN_Z, COLUMNS_FN),
    ("aligned", MODE.ALIGNED, None, PLAN_AB, PLAN_Z, COLUMNS_FN),
    ("expand", MODE.EXPAND, None, PLAN_AB, PLAN_Z, "def f(r):return [r[0]]"),
    (
        "reduce",
        MODE.REDUCE,
        "k",
        literal_plan([{"k": "a"}]),
        literal_plan([{"k": "z"}]),
        ROWS_FN,
    ),
    ("parse", None, None, literal_plan([{"a": 1}]), literal_plan([{"a": 2}]), None),
    ("join", None, None, JOIN_PLAN, JOIN_PLAN_CHANGED, None),
    (
        "pairs",
        None,
        None,
        literal_plan(["q"], ["c"]),
        literal_plan(["q2"], ["c"]),
        None,
    ),
]


@pytest.mark.parametrize("kind,mode,by,plan,changed_plan,code", CASES)
def test_calls(
    build: Builder,
    mount: Put,
    kind: str | None,
    mode: ds.PythonMode | None,
    by: str | None,
    plan: Plan,
    changed_plan: Plan,
    code: str | None,
) -> None:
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
    changed_main = build(changed_plan, kind, code, mode, by)
    miss = changed_main({})["receipts"][0]
    assert miss["key"] != key
    assert miss["disposition"] == "computed"


@pytest.mark.parametrize("view", [None, False, "{", "[]", VIEW % "[]", {}])
def test_fallback(build: Builder, mount: Put, view: Any) -> None:
    mount(None)
    main = build(literal_plan(["a"]), code="def f(r):return r[0]")
    baseline = main({})
    mount(view)
    output = main({})
    assert output["items"] == baseline["items"]
    assert ("receipts" in output) == (view == {})


def test_rows(build: Builder, mount: Put) -> None:
    code = "def f(r,s):return None if r[0] is None else '%s:%s' % (r[0], s)"
    rows = ["a", None, "", json.dumps(MARKER)]
    main = build(literal_plan(rows, seed=list("1234")), code=code)
    mount({})
    keys = [receipt["key"] for receipt in main({})["receipts"][:3]]
    mount(dict(zip(keys, ["S", None, ""])))
    warm = main({})
    assert [item["value"] for item in warm["items"]] == ["S", None, "", MARKER]
    served = [{"key": key, "disposition": "served"} for key in keys]
    assert warm["receipts"] == served + [None]
    other = build(literal_plan(["z", *rows[1:]], seed=list("1234")), code=code)
    assert key_of(other) != keys[0]
    seeded = "def f(r,s):return r[0]"
    seed_keys = {
        key_of(build(literal_plan(["a"], seed=[seed]), code=seeded)) for seed in (0, 1)
    }
    assert len(seed_keys) == 2
    orderings = [{"a": 1, "b": 2}, {"b": 2, "a": 1}]
    ordering_keys = {
        key_of(build(literal_plan([document]), code=COLUMNS_FN))
        for document in orderings
    }
    assert len(ordering_keys) == 2
    surrogate = build(literal_plan(["\ud800"]), code="def f(r):return 'ok'")
    for view, extra in ((None, {}), ({}, {"receipts": [None]})):
        mount(view)
        assert surrogate({}) == {"items": [{"output": "ok", "value": "ok"}]} | extra


def _retrieved(run: str, cell: str, **fields: Any) -> list[dict[str, Any]]:
    item = {
        "index": 0,
        "query": "SELECT c FROM t",
        "table": {"df": json.dumps({"c": {"0": cell}})},
        "rows": 1,
        "run_id": run,
        "access_chain": [{"op": "sql", "run_id": run}],
        "materialized_uri": f"/blobs/retrievals/{run}/result.jsonl",
        "size_bytes": len(run),
    } | fields
    # FlowMesh leaves a field with no value out of the item.
    return [{name: value for name, value in item.items() if value is not None}]


def _run_on(main: Main, path: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    results = json.dumps({"result": {"items": items}})
    (path / "results.json").write_text(results, encoding="utf-8")
    return main({"R": str(path)})


@pytest.mark.parametrize(
    "mode,whole", [(MODE.ROW, None), (MODE.ROW, True), (MODE.LIST, None)]
)
def test_a_step_over_a_retrieval_is_served_on_the_next_run(
    build: Builder, mount: Put, tmp_path: Path, mode: ds.PythonMode, whole: bool | None
) -> None:
    plan: Plan = [{"kind": "stage", "node": "R", "whole": whole}]
    main = build(plan, code="def f(r):return ['v']", mode=mode)
    mount({})
    first = _run_on(main, tmp_path, _retrieved("run-1", "a"))
    key = first["receipts"][0]["key"]
    mount({key: first["items"] if mode is MODE.LIST else "v"})
    again = _run_on(main, tmp_path, _retrieved("run-2", "a"))
    assert again["receipts"] == [{"key": key, "disposition": "served"}]
    changed = _run_on(main, tmp_path, _retrieved("run-2", "b"))
    assert changed["receipts"][0]["disposition"] == "computed"


@pytest.mark.parametrize(
    "first,second,disposition",
    [
        ({"materialized_uri": None}, {"materialized_uri": None}, "served"),
        ({"tokens_in": 5}, {"tokens_in": 9}, "computed"),
        ({"transcript_url": "/t/1"}, {"transcript_url": "/t/2"}, "computed"),
    ],
    ids=["no-blob-address", "agent-tokens", "agent-transcript"],
)
def test_only_the_run_record_is_left_out_of_the_key(
    build: Builder,
    mount: Put,
    tmp_path: Path,
    first: dict[str, Any],
    second: dict[str, Any],
    disposition: str,
) -> None:
    plan: Plan = [{"kind": "stage", "node": "R"}]
    main = build(plan, code="def f(r):return ['v']", mode=MODE.LIST)
    mount({})
    cold = _run_on(main, tmp_path, _retrieved("run-1", "a", **first))
    mount({cold["receipts"][0]["key"]: cold["items"]})
    again = _run_on(main, tmp_path, _retrieved("run-2", "a", **second))
    assert again["receipts"][0]["disposition"] == disposition


def test_every_retrieval_item_field_is_placed_in_or_out_of_the_key() -> None:
    keyed = {
        "index",
        "query",
        "description",
        "params",
        "table",
        "rows",
        "keys",
        "content",
        "size_bytes",
        "transcript_url",
        "tokens_in",
        "tokens_out",
        "steps_taken",
        "replay_latency_ms",
    }
    run_record = lambda_task_helpers._RUN_RECORD
    assert set(DataRetrievalItem.model_fields) == keyed | run_record
    assert keyed.isdisjoint(run_record)
