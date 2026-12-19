"""Replay saved AgentClinic round shapes through one router partition."""

import gzip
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
    "case_id",
    "turn",
    "doctor_hist",
    "patient_hist",
    "meas_hist",
    "question",
    "examiner_info",
    "patient_info",
    "exam_info",
    "correct_diagnosis",
    "completed",
    "correct",
)


def test_replay_of_saved_agentclinic_rounds_counts_and_outcomes() -> None:
    saved = json.loads(gzip.decompress(_FIXTURE.read_bytes()))
    library: Any = {"json": json, "re": re}
    for source in saved["code"].values():
        exec(source, library)
    rules = [
        RouterRuleSpec(branch=branch, match=RouterMatch.EQUALS, value=branch)
        for branch in ("diagnose", "test")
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
    namespace: Any = {"json": json}
    exec(partition_lambda_code(router), namespace)
    route_partition = namespace["route_partition"]
    state = saved["init"]
    routed_rows = 0
    empty_branches = 0
    partition_dispatches = 0
    rounds_with_rows = 0
    tally: list[dict[str, Any]] = []
    for index, round_data in enumerate(saved["rounds"]):
        assert [row["case_id"] for row in state] == round_data["live"]
        for row, route_code in zip(state, round_data["routes"]):
            row["route"] = _BRANCH[route_code]
        branches = route_partition([state])["branches"]
        routed_rows += len(state)
        for branch in _BRANCH.values():
            if not branches[branch]:
                empty_branches += 1
        partition_dispatches += 1
        if any(branches.values()):
            rounds_with_rows += 1
        replies = {
            case_id: (doctor_reply, route, reply)
            for case_id, doctor_reply, route, reply in round_data["replies"]
        }
        doctor_replies = [replies[row["case_id"]][0] for row in state]
        normalized = library["doctor_norm"]([doctor_replies, state])
        expected_routes = [replies[row["case_id"]][1] for row in state]
        assert [row["route"] for row in normalized] == expected_routes
        merged_rows = []
        for row in normalized:
            reply = replies[row["case_id"]][2]
            merged_rows.append(
                library["merge_round"]([{**row, f"{row['route']}_reply": reply}])
            )
        tally_input = [merged_rows, tally] if index else [merged_rows]
        tally = library["tally"](tally_input)[0]["rows"]
        state = [
            {field: row.get(field) for field in _FIELDS}
            for row in tally
            if not row.get("completed")
        ]
    assert routed_rows == 344
    assert empty_branches == 12
    assert partition_dispatches + rounds_with_rows == 40
    assert [row["case_id"] for row in tally] == [str(index) for index in range(30)]
    assert sum(row["correct"] for row in tally) == saved["final_correct"] == 22
