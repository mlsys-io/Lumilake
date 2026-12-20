"""Row Python owner registration and factory signatures, with a fake sink."""

import asyncio
from collections.abc import Iterator, Mapping

import pytest
from pydantic import JsonValue

from lumilake_server.data_specs import PythonMode
from lumilake_server.parser.constructs import LambdaDoc
from lumilake_server.runtime import row_python
from lumilake_server.runtime.row_python import (
    PythonStepSink,
    RowPythonPlacement,
    RowPythonRefusal,
    create_row_python_sink,
    register_row_python_owner,
    validate_placement,
)
from lumilake_server.runtime.row_repeat_plan import (
    CARRY_PORT,
    RowBackend,
    RowInputSlot,
    RowInvariantBinding,
    RowPort,
    RowRepeatPlan,
    RowResourceRequirement,
    RowStep,
    RowTaskType,
)
from lumilake_server.runtime.row_steps import (
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
)

_PLACEMENT = RowPythonPlacement(
    worker_id="wkr-cpu-1",
    ipc_host_root="/run/ll-row/current",
    ipc_container_root="/mnt/ll-row",
)
_KEY = StepKey(
    generation=1,
    repeat_id="llm_updated",
    position=0,
    attempt=0,
    iteration=0,
    step_id="rowstep_prompt",
    occurrence=0,
)


class _FakeSink:
    """A stand-in Python step sink recording submit, cancel and close."""

    def __init__(self) -> None:
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()
        self.submitted: list[PythonStep] = []
        self.cancelled: list[StepKey] = []
        self.closed = False

    def submit(self, step: PythonStep) -> None:
        if self.closed:
            raise RuntimeError("row Python sink is closed")
        self.submitted.append(step)
        self._results.put_nowait(
            StepResult(
                key=step.key,
                outcome=StepOutcome.SUCCEEDED,
                value=[len(step.inputs)],
                usage=None,
                error=None,
            )
        )

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        self.closed = True


class _RecordingOwner:
    """A fake owner factory that records the plan, placement and invariants."""

    def __init__(self) -> None:
        self.calls: list[
            tuple[RowRepeatPlan, RowPythonPlacement, Mapping[str, list[JsonValue]]]
        ] = []
        self.sink = _FakeSink()

    def __call__(
        self,
        plan: RowRepeatPlan,
        placement: RowPythonPlacement,
        invariant_values: Mapping[str, list[JsonValue]],
    ) -> PythonStepSink:
        self.calls.append((plan, placement, invariant_values))
        return self.sink


def _plan() -> RowRepeatPlan:
    step = RowStep(
        step_id="rowstep_prompt",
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
        plan_id="llm_updated",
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


@pytest.fixture
def restore_owner() -> Iterator[None]:
    original = row_python._OWNER_FACTORY
    yield
    row_python._OWNER_FACTORY = original


def test_unregistered_owner_refuses_before_starting(restore_owner: None) -> None:
    with pytest.raises(RowPythonRefusal, match="no row Python owner backend"):
        create_row_python_sink(_plan(), _PLACEMENT, {"Topics": []})


def test_placement_is_checked_before_the_registered_factory(
    restore_owner: None,
) -> None:
    fake = _RecordingOwner()
    register_row_python_owner(fake)
    for placement in (
        RowPythonPlacement(
            worker_id="w",
            ipc_host_root="run/ll-row",
            ipc_container_root="/mnt/ll-row",
        ),
        RowPythonPlacement(
            worker_id="w",
            ipc_host_root="/",
            ipc_container_root="/mnt/ll-row",
        ),
    ):
        with pytest.raises(RowPythonRefusal):
            create_row_python_sink(_plan(), placement, {})
    assert fake.calls == []


def test_registered_owner_factory_receives_plan_placement_and_invariants(
    restore_owner: None,
) -> None:
    fake = _RecordingOwner()
    register_row_python_owner(fake)
    invariants: dict[str, list[JsonValue]] = {"Topics": ["a", "b"]}
    sink = create_row_python_sink(_plan(), _PLACEMENT, invariants)
    assert sink is fake.sink
    assert len(fake.calls) == 1
    plan, placement, passed = fake.calls[0]
    assert plan.authored_id == "Updated"
    assert placement == _PLACEMENT
    assert passed == {"Topics": ["a", "b"]}


async def _next(sink: PythonStepSink) -> StepResult:
    return await sink.next_result()


def test_fake_sink_follows_the_step_sink_protocol(restore_owner: None) -> None:
    fake = _RecordingOwner()
    register_row_python_owner(fake)
    sink = create_row_python_sink(_plan(), _PLACEMENT, {})
    step = PythonStep(key=_KEY, inputs=([{"node_id": "n1"}], ["topic"]))
    sink.submit(step)
    result = asyncio.run(_next(sink))
    assert result.key == _KEY
    assert result.outcome is StepOutcome.SUCCEEDED
    assert result.value == [2]
    assert result.usage is None
    sink.cancel(_KEY)
    assert fake.sink.cancelled == [_KEY]
    asyncio.run(sink.close())
    assert fake.sink.closed
    with pytest.raises(RuntimeError, match="closed"):
        sink.submit(step)


def test_placement_refuses_relative_or_root_ipc_roots() -> None:
    with pytest.raises(RowPythonRefusal, match="absolute path"):
        validate_placement(
            RowPythonPlacement(
                worker_id="w",
                ipc_host_root="run/ll-row",
                ipc_container_root="/mnt/ll-row",
            )
        )
    with pytest.raises(RowPythonRefusal, match="filesystem root"):
        validate_placement(
            RowPythonPlacement(
                worker_id="w",
                ipc_host_root="/",
                ipc_container_root="/mnt/ll-row",
            )
        )
    validate_placement(_PLACEMENT)
