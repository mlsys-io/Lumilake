"""Rowwise chat steps in the per-row RepeatOp controller.

A rowwise ``LLMChatOp`` body step issues one ``ChatStep`` per row of its
``rowwise_columns`` through the step sink, renders each row's template the
way FlowMesh does, passes each row's ``rowwise_seed`` unchanged and delivers
the replies in row order. An empty lane issues nothing and settles with ``[]``.
"""

import asyncio
from typing import Any

from lumilake_server.parser.constructs import RowRepeatOp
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
