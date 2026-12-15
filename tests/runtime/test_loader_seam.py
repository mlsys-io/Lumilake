"""The in-memory stage loader gives what a mounted ``results.json`` gives."""

import json

from lumilake_server.runtime import lambda_task_helpers as helpers

_C = helpers._column
_K = helpers._keep


def test_stored_stage_read_matches_mount_decodes_fresh_and_turns_nan_to_null(tmp_path):
    text = helpers.canonical_result_text({"items": [{"output": {"x": float("nan")}}]})
    value = json.loads(text)["result"]["value"]
    assert value["items"][0]["output"]["x"] is None
    stage = tmp_path / "step"
    stage.mkdir()
    (stage / "results.json").write_text(json.dumps({"result": {"value": value}}))
    entry = {"kind": "stage", "node": "step", "whole": True}
    stored = {"step": text}
    assert _C(entry, {"step": stage}, _K) == _C(entry, {}, _K, stored=stored)
    first = _C(entry, {}, _K, stored=stored)
    second = _C(entry, {}, _K, stored=stored)
    first[0]["x"] = "changed"
    assert second[0]["x"] is None
