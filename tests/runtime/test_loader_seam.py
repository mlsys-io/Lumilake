"""The in-memory stage loader gives what a mounted ``results.json`` gives."""

import json

from lumilake_server.runtime import lambda_task_helpers as helpers


def _stored(value: object) -> dict[str, str]:
    return {"step": helpers.canonical_result_text(value)}


def test_stored_stage_read_matches_a_mounted_result(tmp_path) -> None:
    value = {"items": [{"output": "a"}, {"output": "b"}]}
    mounted = tmp_path / "step"
    mounted.mkdir()
    (mounted / "results.json").write_text(
        json.dumps({"result": {"value": value}}), encoding="utf-8"
    )
    entry = {"kind": "stage", "node": "step"}
    from_mount = helpers._column(entry, {"step": mounted}, helpers._keep)
    assert from_mount == helpers._column(
        entry, {}, helpers._keep, stored=_stored(value)
    )


def test_stored_stage_read_decodes_a_fresh_copy_each_time() -> None:
    entry = {"kind": "stage", "node": "step", "whole": True}
    stored = _stored({"items": [{"output": {"k": "v"}}]})
    first = helpers._column(entry, {}, helpers._keep, stored=stored)
    second = helpers._column(entry, {}, helpers._keep, stored=stored)
    first[0]["k"] = "changed"
    assert second[0]["k"] == "v"


def test_canonical_text_turns_a_non_finite_float_into_null() -> None:
    text = helpers.canonical_result_text({"items": [{"output": {"x": float("nan")}}]})
    assert json.loads(text)["result"]["value"]["items"][0]["output"]["x"] is None
