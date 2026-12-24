"""The per-row RepeatOp controller: admission, refill, iteration, commit."""

import asyncio
import json
from typing import Any

import pytest
from pydantic import JsonValue

from lumilake_server.parser.constructs import JoinOpEntry, LambdaDoc, RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.row_repeat import (
    RowRepeatController,
    RowRepeatError,
)
from lumilake_server.runtime.row_repeat_plan import (
    RowRepeatPlan,
    plan_from_repeat,
)
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
    StepUsage,
)

_FUNCTIONS = {
    "prompt": "def prompt(items):\n    return [str(x) for x in items[0]]",
    "decide": "def decide(items):\n    return items[1]",
}


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.value = start

    def now(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class _FakeSink:
    """A step sink driven by hand: it records submit and cancel calls."""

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

    def deliver(self, key: StepKey, value: list[Any]) -> None:
        self._results.put_nowait(
            StepResult(
                key=key,
                outcome=StepOutcome.SUCCEEDED,
                value=value,
                usage=None,
                error=None,
            )
        )

    def last_key(self, position: int, step_id: str, attempt: int = 0) -> StepKey:
        for step in reversed(self.submitted):
            key = step.key
            if (
                key.position == position
                and key.step_id == step_id
                and key.attempt == attempt
            ):
                return key
        raise AssertionError(f"no submitted step for position {position}")


def _document(body: list[dict[str, Any]]) -> dict[str, Any]:
    return {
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
                "output": body[-1]["id"],
                "body": body,
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }


def _single_step_doc() -> dict[str, Any]:
    return _document(
        [
            {
                "id": "Decide",
                "op": "LambdaOp",
                "inputs": ["$in", "Topics"],
                "mode": "list",
                "fn_name": "decide",
                "uses": ["decide"],
            }
        ]
    )


def _two_step_doc() -> dict[str, Any]:
    return _document(
        [
            {
                "id": "Prompt",
                "op": "LambdaOp",
                "inputs": ["$in", "Topics"],
                "mode": "list",
                "fn_name": "prompt",
                "uses": ["prompt"],
            },
            {
                "id": "Decide",
                "op": "LambdaOp",
                "inputs": ["$in", "Prompt", "Topics"],
                "mode": "list",
                "fn_name": "decide",
                "uses": ["decide"],
            },
        ]
    )


def _plan(document: dict[str, Any]) -> RowRepeatPlan:
    workflow = read_workflow(document)
    repeats = [op for op in workflow.ops if isinstance(op, RowRepeatOp)]
    repeat = repeats[0]
    return plan_from_repeat(
        repeat,
        plan_id="llm_t_Updated_1",
        input_id="input_t_Touched_2",
        gather_id="gather_t_Updated_3",
        invariant_nodes={"Topics": "input_t_Topics_4"},
    )


def _controller(
    document: dict[str, Any],
    invariants: dict[str, list[Any]] | None = None,
) -> tuple[RowRepeatController, _FakeSink, _FakeClock, RowRepeatPlan]:
    plan = _plan(document)
    sink = _FakeSink()
    clock = _FakeClock()
    controller = RowRepeatController(
        plan,
        sink,
        clock,
        invariants if invariants is not None else {"Topics": ["t0", "t1"]},
    )
    return controller, sink, clock, plan


def _rows(count: int) -> list[JsonValue]:
    return [{"node_id": f"u{index}", "n": index} for index in range(count)]


def _row(key: str, accepted: bool = True, **extra: Any) -> dict[str, Any]:
    return {"node_id": key, "accepted": accepted, **extra}


def _ok(
    controller: RowRepeatController,
    sink: _FakeSink,
    position: int,
    step_id: str,
    value: list[Any],
) -> list[int]:
    key = sink.last_key(position, step_id)
    return controller.on_result(
        StepResult(key, StepOutcome.SUCCEEDED, value, None, None)
    )


def test_empty_input_closes_with_empty_output() -> None:
    controller, sink, _clock, _plan_ = _controller(_single_step_doc())
    assert controller.admit([]) == []
    assert sink.submitted == []
    assert controller.completed is True
    assert controller.output == []
    assert controller.active == 0
    assert controller.queued == 0


def test_absent_and_null_keys_are_refused_before_any_issue() -> None:
    controller, sink, _clock, _plan_ = _controller(_single_step_doc())
    with pytest.raises(
        RowRepeatError,
        match="repeat 'Updated' position 1: input row" " has no key 'node_id'",
    ):
        controller.admit([{"node_id": "a"}, {"n": 1}])
    assert sink.submitted == []
    controller2, sink2, _clock2, _plan2 = _controller(_single_step_doc())
    with pytest.raises(RowRepeatError, match="key 'node_id' is null"):
        controller2.admit([{"node_id": "a"}, {"node_id": None}])
    assert sink2.submitted == []


def test_duplicate_keys_are_refused_without_coercing_types() -> None:
    controller, sink, _clock, _plan_ = _controller(_single_step_doc())
    with pytest.raises(RowRepeatError, match="duplicates position 0"):
        controller.admit([{"node_id": "a"}, {"node_id": "a"}])
    assert sink.submitted == []
    controller2, sink2, _clock2, _plan2 = _controller(_single_step_doc())
    with pytest.raises(RowRepeatError, match="duplicates position 0"):
        controller2.admit([{"node_id": 1}, {"node_id": 1}])
    assert sink2.submitted == []
    controller3, sink3, _clock3, _plan3 = _controller(_single_step_doc())
    admitted = controller3.admit([{"node_id": "1"}, {"node_id": 1}])
    assert admitted == [0, 1]
    assert len(sink3.submitted) == 2


def test_admit_in_input_order_up_to_active_bound() -> None:
    controller, sink, _clock, plan = _controller(_single_step_doc())
    rows = _rows(70)
    admitted = controller.admit(rows)
    assert admitted == list(range(64))
    assert controller.active == 64
    assert controller.queued == 6
    assert len(sink.submitted) == 64
    assert [step.key.position for step in sink.submitted] == list(range(64))


def test_freed_position_refills_immediately_in_input_order() -> None:
    controller, sink, _clock, plan = _controller(_single_step_doc())
    controller.admit(_rows(66))
    step_id = plan.steps[0].step_id
    admitted = _ok(controller, sink, 0, step_id, [_row("u0")])
    assert admitted == [64]
    assert controller.active == 64
    assert controller.queued == 1
    assert sink.submitted[-1].key.position == 64
    _ok(controller, sink, 1, step_id, [_row("u1")])
    assert controller.committed[0] == _row("u0")
    assert controller.committed[1] == _row("u1")
    assert controller.completed is False


def test_slow_sibling_does_not_block_the_65th_user() -> None:
    controller, sink, _clock, plan = _controller(_single_step_doc())
    controller.admit(_rows(65))
    step_id = plan.steps[0].step_id
    slow = sink.last_key(0, step_id)
    assert sink.submitted[-1].key.position == 63
    admitted = _ok(controller, sink, 1, step_id, [_row("u1")])
    assert admitted == [64]
    assert sink.submitted[-1].key.position == 64
    assert slow in {step.key for step in sink.submitted}
    assert controller.active == 64
    assert controller.queued == 0


def test_step_issued_when_its_dependencies_complete_and_slots_carry_values() -> None:
    controller, sink, _clock, plan = _controller(
        _two_step_doc(), invariants={"Topics": ["t0", "t1"]}
    )
    ids = {step.authored_id: step.step_id for step in plan.steps}
    controller.admit([{"node_id": "k0", "n": 7}])
    assert len(sink.submitted) == 1
    prompt = sink.submitted[0]
    assert isinstance(prompt, PythonStep)
    assert prompt.key.step_id == ids["Prompt"]
    assert prompt.inputs == (
        [{"node_id": "k0", "n": 7}],
        ["t0", "t1"],
    )
    controller.on_result(
        StepResult(prompt.key, StepOutcome.SUCCEEDED, ["rendered"], None, None)
    )
    assert len(sink.submitted) == 2
    decide = sink.submitted[1]
    assert isinstance(decide, PythonStep)
    assert decide.key.step_id == ids["Decide"]
    assert decide.inputs == (
        [{"node_id": "k0", "n": 7}],
        ["rendered"],
        ["t0", "t1"],
    )


def test_carry_slot_is_the_original_singleton_and_invariants_are_whole() -> None:
    controller, sink, _clock, plan = _controller(
        _two_step_doc(), invariants={"Topics": ["alpha", "beta", "gamma"]}
    )
    rows: list[JsonValue] = [
        {"node_id": "k0", "n": 1},
        {"node_id": "k1", "n": 2},
    ]
    controller.admit(rows)
    first = sink.submitted[0]
    second = sink.submitted[1]
    assert isinstance(first, PythonStep)
    assert isinstance(second, PythonStep)
    assert first.key.position == 0
    assert first.inputs[0] == [rows[0]]
    assert first.inputs[1] == ["alpha", "beta", "gamma"]
    assert second.key.position == 1
    assert second.inputs[0] == [rows[1]]
    assert second.inputs[1] == ["alpha", "beta", "gamma"]


def test_one_current_owner_per_key_and_issued_keys_unique() -> None:
    controller, sink, _clock, plan = _controller(_single_step_doc())
    controller.admit(_rows(65))
    keys = [step.key for step in sink.submitted]
    assert len(keys) == len(set(keys))
    assert {key.position for key in keys} == set(range(64))
    step_id = plan.steps[0].step_id
    first = sink.last_key(0, step_id)
    _ok(controller, sink, 0, step_id, [_row("u0")])
    assert sink.submitted[-1].key.position == 64
    assert sink.submitted[-1].key != first


def test_failed_step_names_repeat_position_attempt_iteration_and_step() -> None:
    controller, sink, _clock, plan = _controller(_two_step_doc())
    controller.admit([{"node_id": "k0"}])
    step = sink.submitted[0]
    with pytest.raises(RowRepeatError) as excinfo:
        controller.on_result(StepResult(step.key, StepOutcome.FAILED, [], None, "boom"))
    message = str(excinfo.value)
    assert "repeat 'Updated'" in message
    assert "position 0" in message
    assert "attempt 0" in message
    assert "iteration 0" in message
    assert plan.steps[0].step_id in message


def test_unsupported_body_steps_are_refused_before_any_issue() -> None:
    no_template = _document([{**_chat_body_entry(), "rowwise_template": None}])
    with pytest.raises(RowRepeatError, match="rowwise_template"):
        RowRepeatController(
            _plan(no_template), _FakeSink(), _FakeClock(), {"Topics": []}
        )
    no_columns = _document([{**_chat_body_entry(), "rowwise_columns": []}])
    with pytest.raises(RowRepeatError, match="rowwise_template"):
        RowRepeatController(
            _plan(no_columns), _FakeSink(), _FakeClock(), {"Topics": []}
        )
    gate_plan = _plan_with_condition(_single_step_doc())
    with pytest.raises(RowRepeatError, match="cannot test the step it gates"):
        RowRepeatController(gate_plan, _FakeSink(), _FakeClock(), {"Topics": []})
    router = _document(
        [
            {
                "id": "Route",
                "op": "RouterOp",
                "inputs": ["$in"],
                "default_branch": "ok",
                "rules": [{"branch": "retry", "match": "equals", "value": "retry"}],
            },
            {
                "id": "Decide",
                "op": "LambdaOp",
                "inputs": ["$in", "Route.ok"],
                "mode": "list",
                "fn_name": "decide",
                "uses": ["decide"],
            },
        ]
    )
    router["ops"][0]["output"] = "Decide"
    RowRepeatController(_plan(router), _FakeSink(), _FakeClock(), {"Topics": []})
    row_reader = json.loads(json.dumps(router))
    row_reader["ops"][0]["body"][1]["mode"] = "row"
    with pytest.raises(RowRepeatError, match="router branch reader must be a list"):
        RowRepeatController(
            _plan(row_reader), _FakeSink(), _FakeClock(), {"Topics": []}
        )


def _chat_body_entry() -> dict[str, Any]:
    return {
        "id": "Decide",
        "op": "LLMChatOp",
        "inputs": ["Topics"],
        "messages": [{"role": "user", "content": "{p}"}],
        "rowwise_template": "{p}",
        "rowwise_columns": [{"label": "p", "node": "Topics"}],
        "config": {"model": "m"},
    }


def _plan_with_condition(document: dict[str, Any]) -> RowRepeatPlan:
    plan = _plan(document)
    step = plan.steps[0]
    return plan.model_copy(
        update={
            "steps": (step.model_copy(update={"condition": {"node": step.step_id}}),)
        }
    )


def _conditional_doc(node: str = "Gate") -> dict[str, Any]:
    return _document(
        [
            {
                "id": "Gate",
                "op": "LambdaOp",
                "inputs": ["$in"],
                "mode": "list",
                "fn_name": "decide",
                "uses": ["decide"],
            },
            {
                "id": "Prompt",
                "op": "LambdaOp",
                "inputs": ["$in", "Gate"],
                "mode": "list",
                "fn_name": "prompt",
                "uses": ["prompt"],
                "condition": {
                    "node": node,
                    "field": "items.0.output.flag",
                    "equals": "on",
                },
            },
            {
                "id": "Decide",
                "op": "LambdaOp",
                "inputs": ["$in", "Prompt"],
                "mode": "list",
                "fn_name": "decide",
                "uses": ["decide"],
            },
        ]
    )


def test_output_row_is_checked_for_count_key_and_boolean_stop() -> None:
    cases: list[tuple[list[JsonValue], str]] = [
        ([], "exactly one row, got 0"),
        ([_row("k0"), _row("k0")], "exactly one row, got 2"),
        (["text"], "not an object"),
        ([{"node_id": "k0"}], "has no stop field 'accepted'"),
        ([{"node_id": "k0", "accepted": "yes"}], "must be a boolean"),
        ([{"accepted": True}], "has no key 'node_id'"),
        ([_row("other")], "key changed"),
    ]
    for value, match in cases:
        controller, sink, _clock, plan = _controller(_single_step_doc())
        controller.admit([{"node_id": "k0"}])
        key = sink.submitted[0].key
        with pytest.raises(RowRepeatError, match=match):
            controller.on_result(
                StepResult(key, StepOutcome.SUCCEEDED, value, None, None)
            )
        assert controller.completed is False


def test_false_stop_flag_retains_row_and_reruns_the_body() -> None:
    controller, sink, _clock, plan = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0", "accepted": False}])
    step_id = plan.steps[0].step_id
    assert len(sink.submitted) == 1
    _ok(controller, sink, 0, step_id, [_row("k0", accepted=False, n=1)])
    assert controller.completed is False
    assert controller.active == 1
    assert len(sink.submitted) == 2
    second = sink.submitted[1]
    assert isinstance(second, PythonStep)
    assert second.key.iteration == 1
    assert second.key.attempt == 0
    assert second.inputs == (
        [_row("k0", accepted=False, n=1)],
        ["t0", "t1"],
    )
    _ok(controller, sink, 0, step_id, [_row("k0", accepted=True, n=2)])
    assert controller.completed is True
    assert controller.output == [_row("k0", accepted=True, n=2)]


def test_false_stop_flag_on_last_allowed_iteration_fails() -> None:
    document = _single_step_doc()
    document["ops"][0]["max_iter"] = 2
    controller, sink, _clock, plan = _controller(document)
    controller.admit([{"node_id": "k0"}])
    step_id = plan.steps[0].step_id
    _ok(controller, sink, 0, step_id, [_row("k0", accepted=False)])
    assert len(sink.submitted) == 2
    key = sink.submitted[1].key
    with pytest.raises(RowRepeatError, match="last allowed iteration"):
        controller.on_result(
            StepResult(
                key,
                StepOutcome.SUCCEEDED,
                [_row("k0", accepted=False)],
                None,
                None,
            )
        )


def test_true_stop_flag_on_last_allowed_iteration_succeeds() -> None:
    document = _single_step_doc()
    document["ops"][0]["max_iter"] = 1
    controller, sink, _clock, plan = _controller(document)
    controller.admit([{"node_id": "k0"}])
    _ok(controller, sink, 0, plan.steps[0].step_id, [_row("k0", accepted=True)])
    assert controller.completed is True
    assert controller.output == [_row("k0", accepted=True)]


def test_unknown_or_duplicate_result_fails_closed() -> None:
    controller, sink, _clock, plan = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    known = sink.submitted[0].key
    bogus = known.__class__(
        generation=known.generation,
        repeat_id=known.repeat_id,
        position=known.position,
        attempt=known.attempt,
        iteration=known.iteration,
        step_id=known.step_id,
        occurrence=99,
    )
    with pytest.raises(RowRepeatError, match="unknown step"):
        controller.on_result(
            StepResult(bogus, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
        )
    controller.on_result(
        StepResult(known, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
    )
    with pytest.raises(RowRepeatError, match="duplicate result"):
        controller.on_result(
            StepResult(known, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
        )


def test_second_admit_is_refused() -> None:
    controller, selector, _clock, _plan_ = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    with pytest.raises(RowRepeatError, match="admit is called once per gather"):
        controller.admit([{"node_id": "k1"}])


def test_first_and_later_admissions_use_the_two_attempt_seconds() -> None:
    controller, sink, clock, _plan_ = _controller(_single_step_doc())
    clock.advance(10.0)
    controller.admit([{"node_id": "a"}, {"node_id": "b"}])
    assert controller.next_deadline() == 50.0
    clock.advance(40.0)
    admitted = controller.expire_due()
    assert admitted == [0, 1]
    assert [step.key.attempt for step in sink.submitted] == [0, 0, 1, 1]
    assert controller.next_deadline() == 130.0
    clock.advance(79.9)
    assert controller.expire_due() == []
    clock.advance(0.1)
    admitted = controller.expire_due()
    assert admitted == [0, 1]
    assert [step.key.attempt for step in sink.submitted] == [0, 0, 1, 1, 2, 2]
    assert controller.next_deadline() == 210.0


def test_expiry_requeues_at_tail_and_old_result_is_late() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    step_id = plan.steps[0].step_id
    controller.admit(_rows(2))
    old_key = sink.last_key(0, step_id)
    old_key_one = sink.submitted[1].key
    clock.advance(40.0)
    admitted = controller.expire_due()
    # both positions expired at the same time; position 0 is requeued first
    assert admitted == [0, 1]
    assert controller.active == 2
    assert controller.queued == 0
    retry_key = sink.last_key(0, step_id, attempt=1)
    retry_key_one = sink.last_key(1, step_id, attempt=1)
    assert retry_key.attempt == 1 and retry_key_one.attempt == 1
    assert retry_key != old_key
    assert retry_key_one != old_key_one
    assert controller.open_calls == 2
    # the expired attempt's results arrive late and change nothing
    assert (
        controller.on_result(
            StepResult(old_key, StepOutcome.SUCCEEDED, [_row("u0")], None, None)
        )
        == []
    )
    assert (
        controller.on_result(
            StepResult(old_key_one, StepOutcome.SUCCEEDED, [_row("u1")], None, None)
        )
        == []
    )
    assert controller.active == 2
    assert controller.committed[0] is None
    # the new attempts complete
    controller.on_result(
        StepResult(
            retry_key,
            StepOutcome.SUCCEEDED,
            [_row("u0", accepted=True, n=7)],
            None,
            None,
        )
    )
    controller.on_result(
        StepResult(
            retry_key_one,
            StepOutcome.SUCCEEDED,
            [_row("u1", accepted=True, n=8)],
            None,
            None,
        )
    )
    assert controller.active == 0
    assert controller.queued == 0
    assert controller.completed is True
    assert controller.output == [
        _row("u0", accepted=True, n=7),
        _row("u1", accepted=True, n=8),
    ]


def test_expiry_during_second_step_does_not_issue_continuation() -> None:
    controller, sink, clock, plan = _controller(_two_step_doc())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    controller.admit([{"node_id": "k0"}])
    _ok(controller, sink, 0, ids["Prompt"], ["rendered"])
    assert len(sink.submitted) == 2
    clock.advance(40.0)
    controller.expire_due()
    # the expired attempt's Decide continuation was never issued; the retry
    # starts again at Prompt
    assert len(sink.submitted) == 3
    retry = sink.submitted[2]
    assert isinstance(retry, PythonStep)
    assert retry.key.step_id == ids["Prompt"]
    assert retry.key.attempt == 1
    assert retry.key.iteration == 0
    assert controller.queued == 0
    assert controller.active == 1


def test_repeated_expiries_advance_attempt_ordinal_and_keep_timer() -> None:
    controller, sink, clock, _plan_ = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    clock.advance(40.0)
    controller.expire_due()
    first_retry = sink.submitted[-1].key
    assert first_retry.attempt == 1
    clock.advance(80.0)
    controller.expire_due()
    second_retry = sink.submitted[-1].key
    assert second_retry.attempt == 2
    clock.advance(80.0)
    controller.expire_due()
    assert sink.submitted[-1].key.attempt == 3


def test_completion_fed_before_expiry_wins_the_tie() -> None:
    controller, sink, clock, _plan_ = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    key = sink.submitted[0].key
    clock.advance(40.0)
    controller.on_result(
        StepResult(key, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
    )
    assert controller.completed is True
    assert controller.expire_due() == []
    assert controller.output == [_row("k0")]


def test_late_success_after_slot_reuse_cannot_change_the_new_attempt() -> None:
    controller, sink, clock, _plan_ = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    old = sink.submitted[0].key
    clock.advance(40.0)
    controller.expire_due()
    new = sink.submitted[1].key
    assert new.position == old.position and new.attempt == 1
    # a late reply from the old attempt is acknowledged and charged, not used
    controller.on_result(
        StepResult(old, StepOutcome.SUCCEEDED, [_row("k0", accepted=True)], None, None)
    )
    assert controller.completed is False
    assert controller.committed[0] is None
    assert controller.active == 1
    controller.on_result(
        StepResult(new, StepOutcome.SUCCEEDED, [_row("k0", accepted=True)], None, None)
    )
    assert controller.completed is True
    assert controller.output == [_row("k0", accepted=True)]


def test_result_with_wrong_attempt_or_iteration_is_fenced() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    key = sink.submitted[0].key
    wrong = StepKey(
        generation=key.generation,
        repeat_id=key.repeat_id,
        position=key.position,
        attempt=key.attempt + 1,
        iteration=key.iteration,
        step_id=key.step_id,
        occurrence=key.occurrence,
    )
    with pytest.raises(RowRepeatError, match="unknown step"):
        controller.on_result(
            StepResult(wrong, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
        )
    assert controller.completed is False


def test_result_for_a_different_position_is_refused() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    key = sink.submitted[0].key
    moved = StepKey(
        generation=key.generation,
        repeat_id=key.repeat_id,
        position=1,
        attempt=key.attempt,
        iteration=key.iteration,
        step_id=key.step_id,
        occurrence=key.occurrence,
    )
    with pytest.raises(RowRepeatError, match="unknown step"):
        controller.on_result(
            StepResult(moved, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
        )


def test_expiry_never_renews_the_job_deadline() -> None:
    plan = _plan(_single_step_doc())
    sink = _FakeSink()
    clock = _FakeClock()
    controller = RowRepeatController(
        plan, sink, clock, {"Topics": []}, job_deadline=50.0
    )
    controller.admit([{"node_id": "k0"}])
    assert controller.next_deadline() == 40.0
    clock.advance(40.0)
    controller.expire_due()
    # first admission deadline was 10+40=50 = job deadline, so expiry at 40
    # leaves the retry bounded by the job deadline 50, not 40+80
    assert controller.next_deadline() == 50.0
    clock.advance(10.0)
    with pytest.raises(RowRepeatError, match="job deadline"):
        controller.expire_due()


def _fork_doc() -> dict[str, Any]:
    """Two independent first steps, then the output step."""
    return _document(
        [
            {
                "id": "Left",
                "op": "LambdaOp",
                "inputs": ["$in", "Topics"],
                "mode": "list",
                "fn_name": "prompt",
                "uses": ["prompt"],
            },
            {
                "id": "Right",
                "op": "LambdaOp",
                "inputs": ["$in", "Topics"],
                "mode": "list",
                "fn_name": "prompt",
                "uses": ["prompt"],
            },
            {
                "id": "Decide",
                "op": "LambdaOp",
                "inputs": ["$in", "Left", "Right"],
                "mode": "list",
                "fn_name": "decide",
                "uses": ["decide"],
            },
        ]
    )


def test_outstanding_cap_blocks_the_129th_and_backpressures_129() -> None:
    controller, sink, clock, plan = _controller(_fork_doc())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    controller.admit(_rows(65))
    assert controller.active == 64
    assert controller.queued == 1
    assert controller.outstanding_calls == 128
    assert len(sink.submitted) == 128
    clock.advance(40.0)
    admitted = controller.expire_due()
    # the first expiry frees a slot that admits position 64; the remaining 63
    # expire into the tail and are admitted as their slots free
    assert admitted == [64, *range(63)]
    # the 129th call is never issued: 128 late calls hold every credit
    assert len(sink.submitted) == 128
    # the 128 calls of the expired attempts are late and still hold the cap;
    # every ready step of the retries is held back, the 129th never issues
    assert controller.outstanding_calls == 128
    assert len(sink.submitted) == 128
    late = sink.submitted[0].key
    controller.on_result(StepResult(late, StepOutcome.SUCCEEDED, ["late"], None, None))
    # one late settlement frees one credit for exactly one ready step
    assert len(sink.submitted) == 129
    assert controller.outstanding_calls == 128
    issued = sink.submitted[-1].key
    assert issued.position == 64
    assert issued.attempt == 0
    assert issued.step_id == ids["Left"]


def test_late_calls_count_toward_the_cap_until_settled() -> None:
    controller, sink, clock, _plan_ = _controller(_fork_doc())
    controller.admit(_rows(64))
    assert controller.outstanding_calls == 128
    clock.advance(40.0)
    admitted = controller.expire_due()
    assert admitted == list(range(64))
    # the 128 calls of the expired attempts are late and still outstanding;
    # the retries are admitted but their steps are held back at the cap
    assert controller.outstanding_calls == 128
    assert controller.active == 64
    assert len(sink.submitted) == 128
    late_keys = [step.key for step in sink.submitted]
    # settle one late call; one retry step is then issued at the cap
    controller.on_result(
        StepResult(late_keys[0], StepOutcome.SUCCEEDED, ["late"], None, None)
    )
    assert controller.outstanding_calls == 128
    assert len(sink.submitted) == 129
    assert sink.submitted[-1].key.attempt == 1
    assert sink.submitted[-1].key.position in range(64)


def test_usage_is_charged_once_for_live_and_late_calls() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    step_id = plan.steps[0].step_id
    controller.admit([{"node_id": "a"}, {"node_id": "b"}])
    first = sink.submitted[0].key
    clock.advance(40.0)
    controller.expire_due()
    retry = sink.last_key(0, step_id, attempt=1)
    one = StepUsage(prompt_tokens=10, completion_tokens=3)
    two = StepUsage(prompt_tokens=20, completion_tokens=7)
    controller.on_result(
        StepResult(first, StepOutcome.SUCCEEDED, [_row("a")], one, None)
    )
    controller.on_result(
        StepResult(retry, StepOutcome.SUCCEEDED, [_row("a", n=1)], two, None)
    )
    assert controller.usage == StepUsage(prompt_tokens=30, completion_tokens=10)
    assert controller.charged_calls == 2
    assert controller.usage.prompt_tokens == 30


def test_no_success_before_late_calls_drain() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    step_id = plan.steps[0].step_id
    controller.admit([{"node_id": "a"}])
    old = sink.submitted[0].key
    clock.advance(40.0)
    controller.expire_due()
    new = sink.last_key(0, step_id, attempt=1)
    controller.on_result(
        StepResult(new, StepOutcome.SUCCEEDED, [_row("a", accepted=True)], None, None)
    )
    assert controller.committed[0] == _row("a", accepted=True)
    assert controller.completed is False
    assert controller.drained is False
    assert controller.output is None
    controller.on_result(
        StepResult(old, StepOutcome.SUCCEEDED, [_row("a")], None, None)
    )
    assert controller.drained is True
    assert controller.completed is True
    assert controller.output == [_row("a", accepted=True)]


def test_cancel_closes_admission_first_and_requests_cancellation() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    controller.admit(_rows(66))
    assert controller.active == 64
    assert controller.queued == 2
    cancelled = controller.cancel()
    assert len(cancelled) == 64
    assert cancelled == sink.cancelled
    assert controller.cancelled is True
    assert controller.active == 0
    assert controller.queued == 0
    with pytest.raises(RowRepeatError, match="admission is closed"):
        controller.admit([{"node_id": "x"}])
    with pytest.raises(RowRepeatError, match="admission is closed"):
        controller.admit([])
    assert controller.cancel() == []
    assert len(sink.cancelled) == 64


def test_cancel_drains_each_settled_call_without_changing_state() -> None:
    controller, sink, clock, plan = _controller(_two_step_doc())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    controller.admit([{"node_id": "a"}])
    prompt = sink.submitted[0].key
    one = StepUsage(prompt_tokens=5, completion_tokens=2)
    controller.on_result(
        StepResult(prompt, StepOutcome.SUCCEEDED, ["rendered"], one, None)
    )
    assert len(sink.submitted) == 2
    cancelled = controller.cancel()
    assert cancelled == [sink.submitted[1].key]
    assert sink.cancelled == cancelled
    assert controller.drained is False
    assert controller.outstanding_calls == 1
    controller.on_result(
        StepResult(cancelled[0], StepOutcome.FAILED, [], None, "cancelled")
    )
    assert controller.drained is True
    assert controller.outstanding_calls == 0
    assert controller.completed is False
    assert controller.output is None
    assert controller.committed == [None]
    assert controller.usage == one
    assert ids["Decide"] == cancelled[0].step_id


def test_ambiguous_execution_fails_closed_without_resampling() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    key = sink.submitted[0].key
    submitted_before = len(sink.submitted)
    with pytest.raises(RowRepeatError) as excinfo:
        controller.on_result(
            StepResult(key, StepOutcome.UNKNOWN, [], None, "lost reply")
        )
    message = str(excinfo.value)
    assert "repeat 'Updated'" in message
    assert "position 0" in message
    assert "attempt 0" in message
    assert "iteration 0" in message
    assert key.step_id in message
    assert "ambiguous" in message
    assert controller.failed is True
    assert len(sink.submitted) == submitted_before
    assert controller.completed is False
    assert controller.output is None
    assert controller.open_calls == 0


def test_expired_call_returning_unknown_fails_closed() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    step_id = plan.steps[0].step_id
    controller.admit([{"node_id": "k0"}])
    old = sink.submitted[0].key
    clock.advance(40.0)
    controller.expire_due()
    with pytest.raises(RowRepeatError) as excinfo:
        controller.on_result(StepResult(old, StepOutcome.UNKNOWN, [], None, "lost"))
    message = str(excinfo.value)
    assert "expired call returned UNKNOWN" in message
    assert "repeat 'Updated'" in message
    assert "position 0" in message
    assert "attempt 0" in message
    assert old.step_id in message
    assert controller.failed is True
    assert controller.completed is False
    assert controller.output is None
    new = sink.last_key(0, step_id, attempt=1)
    controller.on_result(
        StepResult(
            new,
            StepOutcome.SUCCEEDED,
            [_row("k0", accepted=True)],
            None,
            None,
        )
    )
    assert controller.completed is False
    assert controller.output is None


def test_cancelled_call_returning_unknown_drains_without_failing() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    key = sink.submitted[0].key
    cancelled = controller.cancel()
    assert cancelled == [key]
    controller.on_result(StepResult(key, StepOutcome.UNKNOWN, [], None, "lost"))
    assert controller.failed is False
    assert controller.drained is True
    assert controller.outstanding_calls == 0
    assert controller.completed is False
    assert controller.output is None


def test_duplicate_late_result_fails_closed() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    old = sink.submitted[0].key
    clock.advance(40.0)
    controller.expire_due()
    controller.on_result(
        StepResult(old, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
    )
    with pytest.raises(RowRepeatError, match="conflicting duplicate"):
        controller.on_result(
            StepResult(old, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
        )
    assert controller.failed is True
    assert controller.completed is False


def test_conflicting_duplicate_result_fails_closed() -> None:
    controller, sink, clock, plan = _controller(_single_step_doc())
    controller.admit([{"node_id": "k0"}])
    key = sink.submitted[0].key
    controller.on_result(
        StepResult(key, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
    )
    with pytest.raises(RowRepeatError, match="conflicting duplicate"):
        controller.on_result(
            StepResult(key, StepOutcome.SUCCEEDED, [_row("k0")], None, None)
        )


def test_non_output_observer_step_is_refused() -> None:
    document = _document(
        [
            {
                "id": "Side",
                "op": "LambdaOp",
                "inputs": ["$in", "Topics"],
                "mode": "list",
                "fn_name": "prompt",
                "uses": ["prompt"],
            },
            {
                "id": "Decide",
                "op": "LambdaOp",
                "inputs": ["$in", "Topics"],
                "mode": "list",
                "fn_name": "decide",
                "uses": ["decide"],
            },
        ]
    )
    plan = _plan(document)
    with pytest.raises(RowRepeatError, match="does not reach the output"):
        RowRepeatController(plan, _FakeSink(), _FakeClock(), {"Topics": []})


def test_body_condition_skips_a_step_per_row_with_an_empty_port() -> None:
    controller, sink, _clock, plan = _controller(_conditional_doc())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    assert plan.steps[1].condition == {
        "node": ids["Gate"],
        "field": "items.0.output.flag",
        "equals": "on",
    }
    assert ids["Gate"] in plan.steps[1].dependencies
    controller.admit(
        [
            {"node_id": "u0", "accepted": True, "flag": "on"},
            {"node_id": "u1", "accepted": True, "flag": "off"},
            {"node_id": "u2", "accepted": True, "flag": "on"},
        ]
    )
    gate_steps = [step for step in sink.submitted if step.key.step_id == ids["Gate"]]
    assert len(gate_steps) == 3
    _ok_gate(controller, sink, 0, ids["Gate"], flag="on")
    _ok_gate(controller, sink, 1, ids["Gate"], flag="off")
    _ok_gate(controller, sink, 2, ids["Gate"], flag="on")
    prompts = [step for step in sink.submitted if step.key.step_id == ids["Prompt"]]
    assert sorted(step.key.position for step in prompts) == [0, 2]
    for step in prompts:
        _ok(controller, sink, step.key.position, ids["Prompt"], ["p"])
    decides = [step for step in sink.submitted if step.key.step_id == ids["Decide"]]
    assert len(decides) == 3
    skipped = next(step for step in decides if step.key.position == 1)
    assert isinstance(skipped, PythonStep)
    assert skipped.inputs[1] == []
    for step in decides:
        _ok(
            controller,
            sink,
            step.key.position,
            ids["Decide"],
            [_row(f"u{step.key.position}")],
        )
    output = controller.output
    assert output is not None
    assert [row["node_id"] for row in output if isinstance(row, dict)] == [
        "u0",
        "u1",
        "u2",
    ]


def test_body_condition_on_the_carry_row_reads_the_incoming_row() -> None:
    controller, sink, _clock, plan = _controller(_conditional_doc(node="$in"))
    ids = {step.authored_id: step.step_id for step in plan.steps}
    assert plan.steps[1].condition == {
        "node": "carry",
        "field": "items.0.output.flag",
        "equals": "on",
    }
    assert plan.steps[1].condition is not None
    controller.admit([{"node_id": "u0", "accepted": True, "flag": "off"}])
    _ok_gate(controller, sink, 0, ids["Gate"], flag="on")
    assert not any(step.key.step_id == ids["Prompt"] for step in sink.submitted)
    (decide,) = [step for step in sink.submitted if step.key.step_id == ids["Decide"]]
    assert isinstance(decide, PythonStep)
    assert decide.inputs[1] == []
    _ok(controller, sink, 0, ids["Decide"], [_row("u0")])
    assert controller.completed is True


def test_body_condition_on_an_unknown_node_or_output_step_is_refused() -> None:
    unknown = _conditional_doc(node="Nowhere")
    with pytest.raises(RowRepeatError, match="condition node 'Nowhere' is not"):
        RowRepeatController(
            _plan(unknown), _FakeSink(), _FakeClock(), {"Topics": ["t0"]}
        )
    output_condition = _plan(_conditional_doc())
    last = output_condition.steps[-1]
    conditioned = output_condition.model_copy(
        update={
            "steps": (
                *output_condition.steps[:-1],
                last.model_copy(
                    update={
                        "condition": {
                            "node": output_condition.steps[0].step_id,
                            "field": "items.0.output.flag",
                            "equals": "on",
                        }
                    }
                ),
            )
        }
    )
    with pytest.raises(RowRepeatError, match="output step cannot carry a condition"):
        RowRepeatController(conditioned, _FakeSink(), _FakeClock(), {"Topics": []})


def _ok_gate(
    controller: RowRepeatController,
    sink: _FakeSink,
    position: int,
    step_id: str,
    *,
    flag: str,
) -> None:
    _ok(
        controller,
        sink,
        position,
        step_id,
        [{"node_id": f"u{position}", "accepted": True, "flag": flag}],
    )


_ROUTE_FUNCTIONS = {
    "norm": (
        "def norm(items):\n"
        "    row = dict(items[0][0])\n"
        "    row['route'] = row.get('routes', ['test'])[min(int(row.get('turn', 0)),"
        " len(row.get('routes', ['test'])) - 1)]\n"
        "    row['text'] = f\"{row.get('q', '')}#{row.get('turn', 0)}\"\n"
        "    return [row]\n"
    ),
    "finish": (
        "def finish(items):\n"
        "    row = dict(items[1][0])\n"
        "    row['turn'] = int(row.get('turn', 0)) + 1\n"
        "    row['finished'] = row.get('route') == 'diagnose' or row['turn'] >= 3\n"
        "    return [row]\n"
    ),
}


def _route_chat(chat_id: str, branch: str) -> dict[str, Any]:
    return {
        "id": chat_id,
        "op": "LLMChatOp",
        "inputs": [f"Route.{branch}"],
        "messages": [{"role": "user", "content": "{text}"}],
        "rowwise_template": "{text}",
        "rowwise_columns": [
            {
                "label": "text",
                "node": f"Route.{branch}",
                "path": "items.output.text",
            }
        ],
        "config": {"model": "m"},
    }


def _join_doc() -> dict[str, Any]:
    body = [
        {
            "id": "Norm",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "list",
            "fn_name": "norm",
            "uses": ["norm"],
        },
        {
            "id": "Route",
            "op": "RouterOp",
            "inputs": ["Norm"],
            "path": "route",
            "default_branch": "patient",
            "rules": [
                {"branch": "diagnose", "match": "equals", "value": "diagnose"},
                {"branch": "test", "match": "equals", "value": "test"},
            ],
        },
        _route_chat("PatientTurn", "patient"),
        _route_chat("TestTurn", "test"),
        _route_chat("Moderator", "diagnose"),
        {
            "id": "Merge",
            "op": "JoinOp",
            "inputs": [
                "Norm",
                "Route.patient",
                "PatientTurn",
                "Route.test",
                "TestTurn",
                "Route.diagnose",
                "Moderator",
            ],
            "by": "case_id",
            "attach": {
                "patient_reply": "PatientTurn",
                "test_reply": "TestTurn",
                "diagnose_reply": "Moderator",
            },
            "on_missing": "null_fill",
        },
        {
            "id": "Finish",
            "op": "LambdaOp",
            "inputs": ["$in", "Merge"],
            "mode": "list",
            "fn_name": "finish",
            "uses": ["finish"],
        },
    ]
    return {
        "name": "t",
        "inputs": {"Rows": []},
        "functions": _ROUTE_FUNCTIONS,
        "ops": [
            {
                "id": "Live",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "case_id",
                "until": "finished",
                "max_iter": 3,
                "attempt_seconds": [40, 80],
                "output": "Finish",
                "body": body,
            }
        ],
        "outputs": [{"name": "rows", "ref": "Live"}],
    }


def _run_python(plan: RowRepeatPlan, step: PythonStep) -> list[Any]:
    step_def = next(item for item in plan.steps if item.step_id == step.key.step_id)
    op = step_def.op
    if not isinstance(op, LambdaDoc):
        raise AssertionError(f"step {step.key.step_id} is not a LambdaOp")
    namespace: dict[str, Any] = {"json": json}
    exec(compile(op.code, step.key.step_id, "exec"), namespace)
    fn = namespace[op.fn_name]
    value = fn(tuple(step.inputs))
    assert isinstance(value, list)
    return value


def _drain_plan(
    controller: RowRepeatController, sink: _FakeSink, plan: RowRepeatPlan
) -> list[Any]:
    done: set[StepKey] = set()
    replies = 0
    for _ in range(500):
        if controller.completed:
            output = controller.output
            assert output is not None
            return output
        pending = [step for step in sink.submitted if step.key not in done]
        if not pending:
            raise AssertionError("controller waits with no pending step")
        step = pending[0]
        done.add(step.key)
        if isinstance(step, PythonStep):
            value = _run_python(plan, step)
            controller.on_result(
                StepResult(step.key, StepOutcome.SUCCEEDED, value, None, None)
            )
        else:
            replies += 1
            text = f"reply:{step.messages[-1].content}#{replies}"
            controller.on_result(
                StepResult(
                    step.key,
                    StepOutcome.SUCCEEDED,
                    [text],
                    StepUsage(prompt_tokens=1, completion_tokens=1),
                    None,
                )
            )
    raise AssertionError("controller did not complete")


def test_singleton_join_merges_only_the_selected_branch_in_memory() -> None:
    plan = _plan(_join_doc())
    sink = _FakeSink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit([{"case_id": "a", "q": "one", "routes": ["test", "diagnose"]}])
    output = _drain_plan(controller, sink, plan)
    assert len(output) == 1
    row = output[0]
    assert isinstance(row, dict)
    assert row["case_id"] == "a"
    assert row["test_reply"].startswith("reply:one#0#")
    assert row["diagnose_reply"].startswith("reply:one#1#")
    assert "patient_reply" not in row
    assert row["finished"] is True
    chats = [step for step in sink.submitted if isinstance(step, ChatStep)]
    assert len(chats) == 2


def test_join_step_keeps_the_base_row_and_attaches_absent_fields_off() -> None:
    plain = _document(
        [
            {
                "id": "Base",
                "op": "LambdaOp",
                "inputs": ["$in"],
                "mode": "list",
                "fn_name": "decide",
                "uses": ["decide"],
            },
            {
                "id": "Reply",
                "op": "LLMChatOp",
                "inputs": ["Base"],
                "messages": [{"role": "user", "content": "{node_id}"}],
                "rowwise_template": "{node_id}",
                "rowwise_columns": [
                    {"label": "node_id", "node": "Base", "path": "items.output.node_id"}
                ],
                "config": {"model": "m"},
            },
            {
                "id": "Merge",
                "op": "JoinOp",
                "inputs": ["Base", "Reply"],
                "by": "node_id",
                "attach": {"reply": "Reply"},
                "on_missing": "null_fill",
            },
            {
                "id": "Finish",
                "op": "LambdaOp",
                "inputs": ["Merge"],
                "mode": "list",
                "fn_name": "rows",
                "code": "def rows(items):\n    return [dict(items[0][0])]\n",
            },
        ]
    )
    plan = _plan(plain)
    ids = {step.authored_id: step.step_id for step in plan.steps}
    merge = next(step for step in plan.steps if step.authored_id == "Merge")
    assert isinstance(merge.op, JoinOpEntry)
    assert merge.op.attach == {}
    assert [item.field for item in plan.joins] == ["reply"]
    assert plan.joins[0].value_port == ids["Reply"]
    assert plan.joins[0].source_port == ids["Base"]

    controller, sink, _clock, plan = _controller(plain)
    controller.admit([{"node_id": "u0", "accepted": True, "p": "x"}])
    (base,) = [s for s in sink.submitted if s.key.step_id == ids["Base"]]
    assert isinstance(base, PythonStep)
    _ok(controller, sink, 0, ids["Base"], [{"node_id": "u0", "accepted": True}])
    (chat,) = [s for s in sink.submitted if s.key.step_id == ids["Reply"]]
    assert isinstance(chat, ChatStep)
    controller.on_result(
        StepResult(
            chat.key,
            StepOutcome.SUCCEEDED,
            ["hi"],
            StepUsage(prompt_tokens=1, completion_tokens=1),
            None,
        )
    )
    (finish,) = [
        s
        for s in sink.submitted
        if isinstance(s, PythonStep) and s.key.step_id == ids["Finish"]
    ]
    _ok(
        controller,
        sink,
        0,
        ids["Finish"],
        [{"node_id": "u0", "accepted": True, "reply": "hi"}],
    )
    assert controller.completed is True
    output = controller.output
    assert output is not None and len(output) == 1
    row = output[0]
    assert isinstance(row, dict)
    assert row == {"node_id": "u0", "accepted": True, "reply": "hi"}
