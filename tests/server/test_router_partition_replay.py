"""Replay saved AgentClinic round shapes through one router partition."""

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from lumilake_server.ops.router_ops import (
    RouterMatch,
    RouterRuleSpec,
    RouterSpec,
    partition_lambda_code,
)

pytestmark = pytest.mark.usefixtures("lumid_envs")
_FIXTURE = Path(__file__).parent.parent / "fixtures" / "agentclinic_replay.json.gz"
_BRANCH = {"P": "patient", "T": "test", "D": "diagnose"}
_FIELDS = (
    "case_id turn doctor_hist patient_hist meas_hist question examiner_info"
    " patient_info exam_info correct_diagnosis completed correct"
).split()


def test_replay_of_saved_agentclinic_rounds_counts_and_outcomes() -> None:
    saved = json.loads(gzip.decompress(_FIXTURE.read_bytes()))
    lib: Any = {"json": json, "re": re}
    for source in saved["code"].values():
        exec(source, lib)
    rules = [
        RouterRuleSpec(branch=b, match=RouterMatch.EQUALS, value=b)
        for b in ("diagnose", "test")
    ]
    router = RouterSpec.model_validate(
        {
            "id": "Route",
            "inputs": ["Norm"],
            "path": "route",
            "default_branch": "patient",
            "rules": rules,
        }
    )
    ns: Any = {"json": json}
    exec(partition_lambda_code(router), ns)
    part = ns["route_partition"]
    state, counts = saved["init"], [0, 0, 0]
    tally: list[dict[str, Any]] = []
    for index, data in enumerate(saved["rounds"]):
        assert [r["case_id"] for r in state] == data["live"]
        for row, code in zip(state, data["routes"]):
            row["route"] = _BRANCH[code]
        branches = part([state])["branches"]
        counts[0] += len(state)
        counts[1] += sum(not branches[b] for b in _BRANCH.values())
        counts[2] += 1 + bool(any(branches.values()))
        replies = {c: (doc, rt, rb) for c, doc, rt, rb in data["replies"]}
        norm = lib["doctor_norm"]([[replies[r["case_id"]][0] for r in state], state])
        assert [r["route"] for r in norm] == [replies[r["case_id"]][1] for r in state]
        rows = [
            lib["merge_round"]([{**r, r["route"] + "_reply": replies[r["case_id"]][2]}])
            for r in norm
        ]
        tally = lib["tally"]([rows, tally] if index else [rows])[0]["rows"]
        text = json.dumps(tally, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(text).hexdigest() == saved["tally_digests"][index]
        state = [
            {k: r.get(k) for k in _FIELDS} for r in tally if not r.get("completed")
        ]
    assert counts == [344, 12, 40]
    assert [r["case_id"] for r in tally] == [f"{i}" for i in range(30)]
    assert sum(r["correct"] for r in tally) == saved["final_correct"] == 22
