"""Rowwise chat steps in the per-row RepeatOp controller.

A rowwise ``LLMChatOp`` body step issues one ``ChatStep`` per row of its
``rowwise_columns`` through the step sink, renders each row's template the
way FlowMesh does, passes each row's ``rowwise_seed`` unchanged and delivers
the replies in row order. An empty lane issues nothing and settles with ``[]``.
"""

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from lumilake_server.parser.constructs import LambdaDoc, RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.row_repeat import RowRepeatController
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan, plan_from_repeat
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
    StepUsage,
)


class _FakeClock:
    def now(self) -> float:
        return 0.0


class _RecordingSink:
    """Records every submitted step; the test delivers results by hand."""

    def __init__(self) -> None:
        self.submitted: list[ChatStep | PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: ChatStep | PythonStep) -> None:
        self.submitted.append(step)

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        return None

    def chats(self) -> list[ChatStep]:
        return [step for step in self.submitted if isinstance(step, ChatStep)]

    def last_key(self, position: int, step_id: str) -> StepKey:
        for step in reversed(self.submitted):
            if step.key.position == position and step.key.step_id == step_id:
                return step.key
        raise AssertionError(f"no submitted step for position {position} {step_id}")


def _results(
    controller: RowRepeatController,
    sink: _RecordingSink,
    key: StepKey,
    value: list[Any],
    usage: StepUsage | None = None,
) -> list[int]:
    return controller.on_result(
        StepResult(key, StepOutcome.SUCCEEDED, value, usage, None)
    )


def _plan_from_document(document: dict[str, Any]) -> RowRepeatPlan:
    workflow = read_workflow(document)
    (repeat,) = [op for op in workflow.ops if isinstance(op, RowRepeatOp)]
    return plan_from_repeat(
        repeat,
        plan_id="llm_t_Live_1",
        input_id="input_t_Rows_2",
        gather_id="gather_t_Live_3",
        invariant_nodes={},
    )


def _two_lane_document() -> dict[str, Any]:
    functions = {
        "wave_fn": (
            "def wave_body(items):\n"
            "    row = dict(items[0][0])\n"
            "    row['empty_prompt_rows'] = []\n"
            "    row['two_prompt_rows'] = [\n"
            "        {'prompt': 'alpha-0', 'seed': 100},\n"
            "        {'prompt': 'alpha-1', 'seed': 101},\n"
            "    ]\n"
            "    return [row]\n"
        ),
        "finish_fn": (
            "def finish_body(items):\n"
            "    row = dict(items[0][0])\n"
            "    row['empty_reply'] = items[1]\n"
            "    row['two_replies'] = list(items[2])\n"
            "    row['accepted'] = True\n"
            "    return [row]\n"
        ),
    }
    body = [
        {
            "id": "Wave",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "list",
            "fn_name": "wave_entry",
            "code": "def wave_entry(items): return wave_body(items)",
            "uses": ["wave_fn"],
        },
        {
            "id": "EmptyPrompt",
            "op": "LambdaOp",
            "inputs": ["Wave"],
            "mode": "list",
            "fn_name": "empty_prompt",
            "code": ("def empty_prompt(items):\n" "    return []\n"),
        },
        {
            "id": "EmptyLane",
            "op": "LLMChatOp",
            "inputs": ["EmptyPrompt"],
            "messages": [{"role": "user", "content": "{p}"}],
            "rowwise_template": "E:{p}",
            "rowwise_columns": [
                {"label": "p", "node": "EmptyPrompt", "path": "items.output.prompt"}
            ],
            "config": {"model": "m"},
        },
        {
            "id": "TwoPrompt",
            "op": "LambdaOp",
            "inputs": ["Wave"],
            "mode": "list",
            "fn_name": "two_prompt",
            "code": (
                "def two_prompt(items):\n" "    return items[0][0]['two_prompt_rows']\n"
            ),
        },
        {
            "id": "TwoLane",
            "op": "LLMChatOp",
            "inputs": ["TwoPrompt"],
            "messages": [{"role": "user", "content": "{p}"}],
            "system_messages": ["be brief"],
            "rowwise_template": "R:{p}/{k}",
            "rowwise_columns": [
                {"label": "p", "node": "TwoPrompt", "path": "items.output.prompt"},
                {"label": "k", "node": "TwoPrompt", "path": "items.output.seed"},
            ],
            "rowwise_seed": {"node": "TwoPrompt", "path": "items.output.seed"},
            "config": {"model": "m"},
        },
        {
            "id": "Finish",
            "op": "LambdaOp",
            "inputs": ["$in", "EmptyLane", "TwoLane"],
            "mode": "list",
            "fn_name": "finish_entry",
            "code": "def finish_entry(items): return finish_body(items)",
            "uses": ["finish_fn"],
        },
    ]
    return {
        "name": "t",
        "inputs": {"Rows": []},
        "functions": functions,
        "ops": [
            {
                "id": "Live",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "row_id",
                "until": "accepted",
                "max_iter": 4,
                "attempt_seconds": [40, 80],
                "output": "Finish",
                "body": body,
            }
        ],
        "outputs": [{"name": "rows", "ref": "Live"}],
    }


def test_zero_row_lane_issues_nothing_and_two_row_lane_issues_in_order() -> None:
    plan = _plan_from_document(_two_lane_document())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    sink = _RecordingSink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit([{"row_id": "a"}, {"row_id": "b"}])

    waves = [step for step in sink.submitted if isinstance(step, PythonStep)]
    assert [step.key.step_id for step in waves] == [ids["Wave"], ids["Wave"]]
    _results(
        controller,
        sink,
        waves[0].key,
        [
            {
                "row_id": "a",
                "two_prompt_rows": [
                    {"prompt": "alpha-0", "seed": 100},
                    {"prompt": "alpha-1", "seed": 101},
                ],
            }
        ],
    )
    # EmptyPrompt and TwoPrompt issue for position 0, in plan order.
    prompts = [
        step
        for step in sink.submitted
        if isinstance(step, PythonStep) and step.key.position == 0
    ]
    by_id = {step.key.step_id: step for step in prompts}
    _results(controller, sink, by_id[ids["EmptyPrompt"]].key, [])
    _results(
        controller,
        sink,
        by_id[ids["TwoPrompt"]].key,
        [{"prompt": "alpha-0", "seed": 100}, {"prompt": "alpha-1", "seed": 101}],
    )

    # The empty lane issued no chat call and settled with []. TwoLane issued
    # two ChatSteps in row order, each taking one credit.
    chats = sink.chats()
    assert [chat.key.position for chat in chats] == [0, 0]
    assert [chat.key.step_id for chat in chats] == [ids["TwoLane"], ids["TwoLane"]]
    assert [chat.key.occurrence for chat in chats] == [0, 1]
    assert [chat.seed for chat in chats] == [100, 101]
    assert [[(m.role, m.content) for m in chat.messages] for chat in chats] == [
        [("system", "be brief"), ("user", "R:alpha-0/100")],
        [("system", "be brief"), ("user", "R:alpha-1/101")],
    ]
    # Finish waits for both TwoLane rows; the second result arrives first and
    # the replies still reach Finish in row order. Only real ChatSteps count
    # against the credit cap: 2 issued, not 129.
    _results(controller, sink, chats[1].key, ["reply-1"])
    assert controller.outstanding_calls == 2
    finishes = [
        step
        for step in sink.submitted
        if isinstance(step, PythonStep) and step.key.step_id == ids["Finish"]
    ]
    assert finishes == []
    _results(controller, sink, chats[0].key, ["reply-0"])
    finishes = [
        step
        for step in sink.submitted
        if isinstance(step, PythonStep) and step.key.step_id == ids["Finish"]
    ]
    assert len(finishes) == 1
    carry, empty_replies, two_replies = finishes[0].inputs
    first_row = carry[0]
    assert isinstance(first_row, dict)
    assert first_row["row_id"] == "a"
    assert empty_replies == []
    assert two_replies == ["reply-0", "reply-1"]


def test_empty_lane_alone_settles_without_any_chat_call() -> None:
    document = _two_lane_document()
    body = document["ops"][0]["body"]
    body[:] = [entry for entry in body if entry["id"] not in ("TwoPrompt", "TwoLane")]
    body[-1]["inputs"] = ["$in", "EmptyLane"]
    body[-1]["uses"] = []
    body[-1]["code"] = (
        "def finish_entry(items):\n"
        "    row = dict(items[0][0])\n"
        "    row['empty_reply'] = items[1]\n"
        "    row['accepted'] = True\n"
        "    return [row]\n"
    )
    plan = _plan_from_document(document)
    ids = {step.authored_id: step.step_id for step in plan.steps}
    sink = _RecordingSink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit([{"row_id": "a"}])
    wave = sink.submitted[0]
    assert isinstance(wave, PythonStep)
    _results(controller, sink, wave.key, [{"row_id": "a"}])
    prompt = next(
        step
        for step in sink.submitted
        if isinstance(step, PythonStep) and step.key.step_id == ids["EmptyPrompt"]
    )
    _results(controller, sink, prompt.key, [])
    assert sink.chats() == []
    assert controller.outstanding_calls == 1
    finishes = [
        step
        for step in sink.submitted
        if isinstance(step, PythonStep) and step.key.step_id == plan.output.port
    ]
    assert len(finishes) == 1
    assert finishes[0].inputs[1] == []


HABERMAS_YAML = Path(
    "/home/zhengyuan/lumilake/lumilake.experiment-habermas-live"
    "/workloads/habermas_machine/lumilake/habermas-machine-live.yaml"
)
HABERMAS_SCRATCH = Path("/home/zhengyuan/lumilake/scratch")


def _habermas_plan() -> RowRepeatPlan:
    document = yaml.safe_load(HABERMAS_YAML.read_text(encoding="utf-8"))
    workflow = read_workflow(document)
    (repeat,) = [op for op in workflow.ops if isinstance(op, RowRepeatOp)]
    return plan_from_repeat(
        repeat,
        plan_id="llm_habermas_machine_live_Live_1",
        input_id="input_habermas_machine_live_Debates_2",
        gather_id="gather_Live",
        invariant_nodes={},
    )


def _habermas_replies(raw_dir: Path) -> dict[str, str]:
    by_sha: dict[str, str] = {}
    for path in sorted(raw_dir.glob("results_wfl-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("task_type") != "inference":
                continue
            for item in (record.get("result") or {}).get("items") or []:
                outputs = item.get("output") if isinstance(item, dict) else None
                if isinstance(outputs, list):
                    for reply in outputs:
                        if isinstance(reply, str):
                            by_sha.setdefault(
                                hashlib.sha256(reply.encode()).hexdigest(), reply
                            )
    return by_sha


class _QueueSink:
    """Collects submitted steps for the test loop to answer in order."""

    def __init__(self) -> None:
        self.pending: list[ChatStep | PythonStep] = []
        self.cancelled: list[StepKey] = []

    def submit(self, step: ChatStep | PythonStep) -> None:
        self.pending.append(step)

    async def next_result(self) -> StepResult:
        raise AssertionError("the test loop answers synchronously")

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        return None


@pytest.mark.skipif(
    not (
        HABERMAS_YAML.is_file()
        and (HABERMAS_SCRATCH / "habermas-64slot/keys.json").is_file()
    ),
    reason="the Habermas harness checkout and scratch keys are not present",
)
def test_habermas_plan_matches_keys_json_messages_seeds_and_order() -> None:
    plan = _habermas_plan()
    steps = {step.step_id: step for step in plan.steps}
    keys = json.loads(
        (HABERMAS_SCRATCH / "habermas-64slot/keys.json").read_text(encoding="utf-8")
    )
    replies = _habermas_replies(HABERMAS_SCRATCH / "habermas-refill-replay/raw")
    units = [
        json.loads(line)
        for line in (HABERMAS_SCRATCH / "habermas-parity-091537/iterations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ][:2]
    rows = [
        {
            "debate_id": unit["id"],
            "question": unit["question"],
            "opinions": list(unit["opinions"]),
            "critiques": list(unit["critiques"]),
            "seed": unit["seed"],
        }
        for unit in units
    ]
    document = yaml.safe_load(HABERMAS_YAML.read_text(encoding="utf-8"))
    namespace: dict[str, Any] = {"json": json, "re": re, "np": np}
    for source in document["functions"].values():
        exec(compile(source, str(HABERMAS_YAML), "exec"), namespace)
    prepared = namespace["prepare_entry"]([rows])
    assert len(prepared) == 2

    calls_for_unit: dict[int, list[tuple[str, int, int]]] = {0: [], 1: []}
    functions: dict[str, Any] = {}
    sink = _QueueSink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit(prepared)
    made: list[tuple[int, str, int, int]] = []
    while not controller.completed:
        if not sink.pending:
            raise AssertionError("controller is waiting with no pending step")
        step = sink.pending.pop(0)
        if isinstance(step, PythonStep):
            step_op = steps[step.key.step_id].op
            if not isinstance(step_op, LambdaDoc):
                raise AssertionError(f"step {step.key.step_id} is not a LambdaOp")
            if step.key.step_id not in functions:
                local: dict[str, Any] = {"json": json, "re": re, "np": np}
                exec(compile(step_op.code, step.key.step_id, "exec"), local)
                functions[step.key.step_id] = local[step_op.fn_name]
            value = functions[step.key.step_id](tuple(step.inputs))
            controller.on_result(
                StepResult(step.key, StepOutcome.SUCCEEDED, list(value), None, None)
            )
            continue
        user_messages = [m for m in step.messages if m.role == "user"]
        assert len(step.messages) == 1 and len(user_messages) == 1
        prompt = user_messages[0].content
        authored = steps[step.key.step_id].authored_id
        unit = step.key.position
        matches = [
            call
            for call in keys["calls"]
            if call["unit"] == unit
            and call["prompt"] == prompt
            and call["seed"] == step.seed
            and (call["unit"], call["stage_name"], call["row"], call["attempt"])
            not in made
        ]
        if len(matches) != 1:
            raise AssertionError(
                f"expected one keys.json call for unit {unit} {authored}"
                f" seed {step.seed}, found {len(matches)}"
            )
        call = matches[0]
        lane_prefix, lane_number = authored[0], int(authored[1])
        assert call["row"] == lane_number
        allowed_stages = (
            ("r0_statements", "r1_statements")
            if lane_prefix == "S"
            else ("r0_rankings", "r1_rankings")
        )
        assert call["stage_name"] in allowed_stages
        made.append((call["unit"], call["stage_name"], call["row"], call["attempt"]))
        calls_for_unit[unit].append((call["stage_name"], call["row"], call["attempt"]))
        controller.on_result(
            StepResult(
                step.key,
                StepOutcome.SUCCEEDED,
                [replies[call["saved_reply_sha256"]]],
                StepUsage(prompt_tokens=1, completion_tokens=1),
                None,
            )
        )
        # Every keyed call of a lane is issued once per attempt; a lane that
        # issued no rows (later stages) must not have produced a chat step.
    for call in keys["calls"]:
        if call["unit"] in (0, 1):
            assert (
                call["unit"],
                call["stage_name"],
                call["row"],
                call["attempt"],
            ) in made
    assert not any(step.key.position not in (0, 1) for step in sink.pending)
    output = controller.output
    assert output is not None and len(output) == 2
    results = {item["unit"]: item for item in keys["results"]}
    for index, row in enumerate(output):
        assert isinstance(row, dict)
        want = results[index]
        assert row["final_winner"] == want["final_winner"]
        sorted_statements = row["final_sorted_statements"]
        assert isinstance(sorted_statements, list)
        assert [str(v) for v in sorted_statements] == [
            str(v) for v in want["final_sorted_statements"]
        ]
    expected_total = sum(1 for call in keys["calls"] if call["unit"] in (0, 1))
    assert len(made) == expected_total
    assert _expected_order(keys["calls"], 0) == calls_for_unit[0]
    assert _expected_order(keys["calls"], 1) == calls_for_unit[1]


def _expected_order(
    calls: list[dict[str, Any]], unit: int
) -> list[tuple[str, int, int]]:
    return [
        (call["stage_name"], call["row"], call["attempt"])
        for call in calls
        if call["unit"] == unit
    ]
