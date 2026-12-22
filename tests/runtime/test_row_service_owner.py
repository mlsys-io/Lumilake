"""RowServiceOwner: the Python child is released only before a competing cut."""

import asyncio
from typing import Any

import pytest

from lumilake_server.data_specs import PythonMode
from lumilake_server.parser.constructs import LambdaDoc
from lumilake_server.runtime.row_repeat_plan import (
    CARRY_PORT,
    RowBackend,
    RowInputSlot,
    RowInvariantBinding,
    RowPlacement,
    RowPort,
    RowRepeatPlan,
    RowResourceRequirement,
    RowStep,
    RowTaskType,
)
from lumilake_server.runtime.row_services import RowServiceOwner
from lumilake_server.runtime.row_steps import (
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
)
from tests.support.clock import VirtualClock


def _plan(
    plan_id: str = "llm_updated",
    step_id: str = "rowstep_prompt",
) -> RowRepeatPlan:
    step = RowStep(
        step_id=step_id,
        authored_id="ProfilePrompt",
        op=LambdaDoc(
            id="ProfilePrompt",
            op="LambdaOp",
            inputs=["$in", "Topics"],
            mode=PythonMode.LIST,
            fn_name="profile_prompt",
            code="def profile_prompt(inputs):\n    return inputs",
        ),
        inputs=(
            RowInputSlot(kind="port", name=CARRY_PORT),
            RowInputSlot(kind="invariant", name="Topics"),
        ),
        requirement=RowResourceRequirement(
            task_type=RowTaskType.PYTHON,
            backend=RowBackend.PYTHON,
            mode=PythonMode.LIST,
        ),
    )
    return RowRepeatPlan(
        plan_id=plan_id,
        authored_id="Updated",
        input_id="input_touched",
        gather_id="gather_updated",
        invariants=(RowInvariantBinding(name="Topics", node="input_topics"),),
        key="node_id",
        until="accepted",
        max_iter=16,
        attempt_seconds=(40.0, 80.0),
        steps=(step,),
        output=RowPort(port="rowstep_prompt"),
    )


class _FakePythonSink:
    def __init__(self) -> None:
        self.submitted: list[PythonStep] = []
        self.closed = False
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: PythonStep) -> None:
        if self.closed:
            raise RuntimeError("python sink closed")
        self.submitted.append(step)
        self._results.put_nowait(
            StepResult(
                key=step.key,
                outcome=StepOutcome.SUCCEEDED,
                value=[1],
                usage=None,
                error=None,
            )
        )

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        return None

    async def close(self) -> None:
        self.closed = True


class _UnusedJournal:
    async def append(self, record: Any) -> None:
        raise AssertionError("journal must not be used in this test")

    def barrier(self) -> int:
        raise AssertionError("journal must not be used in this test")

    async def wait_committed(self, target: int) -> None:
        raise AssertionError("journal must not be used in this test")

    async def flush(self) -> None:
        raise AssertionError("journal must not be used in this test")

    def note_service_started(self, record: Any) -> None:
        raise AssertionError("journal must not be used in this test")


class _UnusedFlowMesh:
    base_url = "http://127.0.0.1:1"

    async def submit_workflow(self, workflow: dict[str, Any]) -> Any:
        raise AssertionError("FlowMesh must not be used in this test")

    async def list_workflows(self) -> list[Any]:
        raise AssertionError("FlowMesh must not be used in this test")

    async def retrieve_task(self, task_id: str) -> Any:
        raise AssertionError("FlowMesh must not be used in this test")

    async def stop_task(self, task_id: str) -> None:
        raise AssertionError("FlowMesh must not be used in this test")

    async def cancel_workflow(self, workflow_id: str) -> None:
        raise AssertionError("FlowMesh must not be used in this test")


def _owner(
    monkeypatch: pytest.MonkeyPatch,
    worker_id: str = "cpu-1",
) -> tuple[RowServiceOwner, list[_FakePythonSink]]:
    plan = _plan()
    placements = {
        plan.plan_id: RowPlacement(
            plan_id=plan.plan_id,
            step_workers={"rowstep_prompt": worker_id},
        )
    }
    owner = RowServiceOwner(
        {plan.plan_id: plan},
        placements,
        _UnusedJournal(),
        _UnusedFlowMesh(),
        expected_uid=0,
        clock=VirtualClock(),
    )
    created: list[_FakePythonSink] = []

    def fake_python_sink(self: RowServiceOwner) -> Any:
        if self._python is None:
            sink = _FakePythonSink()
            created.append(sink)
            self._python = sink
            self._python_worker_id = worker_id
        return self._python

    monkeypatch.setattr(RowServiceOwner, "_python_sink", fake_python_sink)
    return owner, created


def _step(position: int = 0) -> PythonStep:
    return PythonStep(
        key=StepKey(
            generation=1,
            repeat_id="llm_updated",
            position=position,
            attempt=0,
            iteration=0,
            step_id="rowstep_prompt",
            occurrence=0,
        ),
        inputs=([{"node_id": "a"}], ["t"]),
    )


@pytest.mark.asyncio
async def test_before_cut_on_another_worker_keeps_the_child_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, created = _owner(monkeypatch)
    sink = owner._step_sink()
    sink.submit(_step())
    assert (await sink.next_result()).outcome is StepOutcome.SUCCEEDED
    assert len(created) == 1
    await owner.before_cut(frozenset({"cpu-2"}))
    assert not created[0].closed
    assert owner._python is created[0]
    sink.submit(_step(1))
    assert (await sink.next_result()).outcome is StepOutcome.SUCCEEDED
    assert len(created) == 1
    assert created[0].submitted == [_step(), _step(1)]


@pytest.mark.asyncio
async def test_before_cut_on_the_child_worker_releases_and_starts_a_fresh_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, created = _owner(monkeypatch)
    sink = owner._step_sink()
    sink.submit(_step())
    assert (await sink.next_result()).outcome is StepOutcome.SUCCEEDED
    await owner.before_cut(frozenset({"cpu-1"}))
    assert created[0].closed
    assert owner._python is None
    sink.submit(_step(1))
    assert (await sink.next_result()).outcome is StepOutcome.SUCCEEDED
    assert len(created) == 2
    assert created[1].submitted == [_step(1)]
    await owner.close()


@pytest.mark.asyncio
async def test_before_cut_without_a_child_does_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, created = _owner(monkeypatch)
    await owner.before_cut(frozenset({"cpu-1"}))
    assert created == []
    assert owner._python is None
    sink = owner._step_sink()
    assert created == []
    sink.submit(_step())
    assert (await sink.next_result()).outcome is StepOutcome.SUCCEEDED
    assert len(created) == 1
    await owner.close()
    assert created[0].closed
