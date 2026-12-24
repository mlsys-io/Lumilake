"""The asyncio gather driver around the per-row controller."""

import asyncio
from typing import Any

import pytest
from pydantic import JsonValue

from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.row_gather import GatherDriver
from lumilake_server.runtime.row_repeat import RowRepeatError
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan, plan_from_repeat
from lumilake_server.runtime.row_steps import (
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
)

_FUNCTIONS = {
    "decide": (
        "def decide(items):\n"
        "    row = dict(items[0][0])\n"
        "    row['n'] = int(row.get('n', 0)) + 1\n"
        "    row['accepted'] = row['n'] >= 2\n"
        "    return [row]\n"
    ),
}


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.value = start

    def now(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class _ScriptedSink:
    """A sink that answers each submitted step with a caller-supplied reply."""

    def __init__(self, answer: Any, answer_cancel: bool = False) -> None:
        self._answer = answer
        self._answer_cancel = answer_cancel
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: Any) -> None:
        assert isinstance(step, PythonStep)
        self.submitted.append(step)
        reply = self._answer(step)
        if reply is None:
            return
        self._results.put_nowait(
            StepResult(
                key=step.key,
                outcome=StepOutcome.SUCCEEDED,
                value=reply,
                usage=None,
                error=None,
            )
        )

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)
        if self._answer_cancel:
            self._results.put_nowait(
                StepResult(key, StepOutcome.FAILED, [], None, "cancelled")
            )

    async def close(self) -> None:
        return None


def _plan(max_iter: int = 4) -> RowRepeatPlan:
    document = {
        "name": "t",
        "inputs": {"Rows": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Loop",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": max_iter,
                "attempt_seconds": [1, 2],
                "output": "Step",
                "body": [
                    {
                        "id": "Step",
                        "op": "LambdaOp",
                        "inputs": ["$in"],
                        "mode": "list",
                        "fn_name": "decide",
                        "uses": ["decide"],
                    }
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Loop"}],
    }
    workflow = read_workflow(document)
    (repeat,) = [op for op in workflow.ops if isinstance(op, RowRepeatOp)]
    return plan_from_repeat(
        repeat,
        plan_id="llm_t_Loop_1",
        input_id="input_t_Rows_2",
        gather_id="gather_t_Loop_3",
        invariant_nodes={},
    )


def _step_value(step: PythonStep) -> list[JsonValue]:
    first = step.inputs[0][0]
    row = dict(first) if isinstance(first, dict) else {}
    previous = row.get("n", 0)
    count = (previous if isinstance(previous, int) else 0) + 1
    row["n"] = count
    row["accepted"] = count >= 2
    return [row]


def test_gather_runs_rows_to_an_ordered_output() -> None:
    plan = _plan()
    sink = _ScriptedSink(_step_value)
    driver = GatherDriver(sink, clock=_FakeClock())
    outcome = asyncio.run(driver.run(plan, [{"node_id": "b"}, {"node_id": "a"}], {}))
    assert outcome.rows == [
        {"node_id": "b", "n": 2, "accepted": True},
        {"node_id": "a", "n": 2, "accepted": True},
    ]
    assert outcome.issued_steps == 4
    assert outcome.settled_steps == 4


def test_gather_expires_a_silent_attempt_and_retries_it() -> None:
    plan = _plan()
    clock = _FakeClock()

    def answer(step: PythonStep) -> list[JsonValue] | None:
        if step.key.position == 0 and step.key.attempt == 0:
            return None
        return _step_value(step)

    sink = _ScriptedSink(answer)
    driver = GatherDriver(sink, clock=clock)
    task_box: dict[str, Any] = {}

    async def scenario() -> Any:
        task_box["task"] = asyncio.create_task(driver.run(plan, [{"node_id": "a"}], {}))
        await asyncio.sleep(0.01)
        late_key = sink.submitted[0].key
        clock.advance(1.5)
        await asyncio.sleep(0.2)
        # The late reply of the expired attempt must be ignored.
        sink._results.put_nowait(
            StepResult(
                late_key,
                StepOutcome.SUCCEEDED,
                [{"node_id": "a", "n": 99, "accepted": True}],
                None,
                None,
            )
        )
        return await asyncio.wait_for(task_box["task"], 2)

    outcome = asyncio.run(scenario())
    assert outcome.rows == [{"node_id": "a", "n": 2, "accepted": True}]
    assert [step.key.attempt for step in sink.submitted[:2]] == [0, 1]


def test_gather_cancel_stops_and_drains_submitted_steps() -> None:
    plan = _plan()

    def answer(step: PythonStep) -> list[JsonValue] | None:
        return None

    sink = _ScriptedSink(answer, answer_cancel=True)
    state = {"cancelled": False}

    async def is_cancelled() -> bool:
        return state["cancelled"]

    async def scenario() -> None:
        driver = GatherDriver(sink, clock=_FakeClock(), is_cancelled=is_cancelled)
        task = asyncio.create_task(driver.run(plan, [{"node_id": "a"}], {}))
        await asyncio.sleep(0.02)
        state["cancelled"] = True
        with pytest.raises(RequestCancelledError):
            await asyncio.wait_for(task, 2)

    asyncio.run(scenario())
    assert sink.cancelled == [sink.submitted[0].key]


def test_gather_reader_failure_fails_closed() -> None:
    plan = _plan()

    class _BrokenSink(_ScriptedSink):
        def submit(self, step: Any) -> None:
            self.submitted.append(step)

        async def next_result(self) -> StepResult:
            raise RuntimeError("reader down")

    sink = _BrokenSink(lambda step: None)
    driver = GatherDriver(sink, clock=_FakeClock())
    with pytest.raises(RowRepeatError, match="result reader failed"):
        asyncio.run(driver.run(plan, [{"node_id": "a"}], {}))
    assert sink.cancelled == [sink.submitted[0].key]


def test_gather_failed_step_fails_naming_the_step_and_cancels_the_rest() -> None:
    plan = _plan()
    sink = _ScriptedSink(lambda step: None, answer_cancel=True)

    async def scenario() -> None:
        driver = GatherDriver(sink, clock=_FakeClock())
        task = asyncio.create_task(
            driver.run(plan, [{"node_id": "a"}, {"node_id": "b"}], {})
        )
        await asyncio.sleep(0.02)
        first, second = sorted(sink.submitted, key=lambda s: s.key.position)
        sink._results.put_nowait(
            StepResult(
                first.key, StepOutcome.SUCCEEDED, [_step_value(first)[0]], None, None
            )
        )
        await asyncio.sleep(0.02)
        sink._results.put_nowait(
            StepResult(second.key, StepOutcome.FAILED, [], None, "boom")
        )
        with pytest.raises(RowRepeatError, match="boom"):
            await asyncio.wait_for(task, 2)

    asyncio.run(scenario())
    assert sink.cancelled, "the unfinished row's step is cancelled"
