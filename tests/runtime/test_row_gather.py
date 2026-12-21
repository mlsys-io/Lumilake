"""Gather driver: journaled submits/results around the row controller."""

import asyncio
from typing import Any

import pytest
from pydantic import JsonValue

from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.row_gather import GatherDriver
from lumilake_server.runtime.row_journal import (
    RowJournal,
    StepIssueRecord,
    StepResultRecord,
    parse_manifest,
    parse_segment,
)
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan, plan_from_repeat
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
    StepUsage,
)
from lumilake_server.utils.job_storage import InMemoryJobStorage

_FUNCTIONS = {"decide": "def decide(items):\n    return items[0]"}


class _FakeSink:
    """Answers each submitted step immediately with a canned output row."""

    def __init__(self, reply_for: dict[int, list[Any]]) -> None:
        self.reply_for = reply_for
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: ChatStep | PythonStep) -> None:
        if not isinstance(step, PythonStep):
            raise AssertionError("only python steps run in the row body")
        self.submitted.append(step)
        key = step.key
        row = self.reply_for[key.position].pop(0)
        self._results.put_nowait(
            StepResult(
                key=key,
                outcome=StepOutcome.SUCCEEDED,
                value=[row],
                usage=StepUsage(prompt_tokens=1, completion_tokens=2),
                error=None,
            )
        )

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        return None


def _plan() -> RowRepeatPlan:
    document = {
        "name": "t",
        "inputs": {"Touched": [], "Topics": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 16,
                "attempt_seconds": [40, 80],
                "output": "Decide",
                "body": [
                    {
                        "id": "Decide",
                        "op": "LambdaOp",
                        "inputs": ["$in", "Topics"],
                        "mode": "list",
                        "fn_name": "decide",
                        "uses": ["decide"],
                    }
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }
    workflow = read_workflow(document)
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    return plan_from_repeat(
        repeat,
        plan_id="p1",
        input_id="input_node",
        gather_id="gather_node",
        invariant_nodes={"Topics": "inv_node"},
    )


@pytest.mark.asyncio
async def test_gather_driver_journals_issues_and_results_and_orders_rows() -> None:
    plan = _plan()
    rows: list[JsonValue] = [
        {"node_id": "a", "accepted": False},
        {"node_id": "b", "accepted": True},
    ]
    replies = {
        0: [
            {"node_id": "a", "accepted": False},
            {"node_id": "a", "accepted": True},
        ],
        1: [{"node_id": "b", "accepted": True}],
    }
    sink = _FakeSink(replies)
    storage = InMemoryJobStorage()
    journal = RowJournal(storage, "job-1", "exec-1")
    journal.start()
    outcome = await GatherDriver(sink, journal).run(plan, rows, {"Topics": ["t1"]})
    await journal.close()
    assert outcome.rows == [
        {"node_id": "a", "accepted": True},
        {"node_id": "b", "accepted": True},
    ]
    assert outcome.usage == StepUsage(prompt_tokens=3, completion_tokens=6)
    assert outcome.issued_steps == 3
    assert outcome.settled_steps == 3
    manifest_body, _ = storage._blobs[journal.manifest_key]
    manifest = parse_manifest(manifest_body)
    records = []
    for segment in manifest.segments:
        body, _ = storage._blobs[segment]
        records.extend(parse_segment(body))
    issues = [r for r in records if isinstance(r, StepIssueRecord)]
    results = [r for r in records if isinstance(r, StepResultRecord)]
    assert len(issues) == 3
    assert len(results) == 3
    assert all(r.side.value == "python" for r in issues)
    assert [r.key.position for r in issues] == [0, 1, 0]
    assert [r.key.position for r in results] == [0, 1, 0]
    assert results[0].reply == [{"node_id": "a", "accepted": False}]
    assert results[2].reply == [{"node_id": "a", "accepted": True}]
    assert results[0].usage == StepUsage(prompt_tokens=1, completion_tokens=2)
