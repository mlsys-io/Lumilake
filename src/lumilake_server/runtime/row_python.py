"""Per-row Python steps in one warm child: the owner registration and factory.

A keyed ``RepeatOp`` runs its Python steps through one hardened Python task
living for the whole job. This module freezes the names the controller side
calls: the plan's compiled program table, the closed CPU placement, and the
owner factory that returns the Python half of ``StepSink``.
"""

from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from lumilake_server.data_specs import PythonMode
from lumilake_server.runtime.row_repeat_plan import RowInputSlot, RowRepeatPlan
from lumilake_server.runtime.row_steps import (
    PythonStep,
    StepKey,
    StepResult,
)

MAX_ROW_PYTHON_PROGRAMS = 256
"""The most compiled programs one repeat plan may hold."""
MAX_ROW_PYTHON_MEMBERS = 64
"""The most members one compiled program may hold."""


class RowPythonMemberInputKind(StrEnum):
    """Where one member input comes from: a program slot or the previous member."""

    SLOT = "slot"
    PREV = "prev"


class RowPythonMemberInput(BaseModel):
    """Where one member input comes from: a program slot, or the previous member."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: RowPythonMemberInputKind
    slot: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _slot_when_slot(self) -> Self:
        if self.kind is RowPythonMemberInputKind.SLOT and self.slot is None:
            raise ValueError("a slot member input needs a slot index")
        if self.kind is RowPythonMemberInputKind.PREV and self.slot is not None:
            raise ValueError("a prev member input takes no slot index")
        return self


class RowPythonMember(BaseModel):
    """One member function of a compiled program, with its fixed deadline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str = Field(min_length=1)
    authored_id: str = Field(min_length=1)
    fn_name: str = Field(min_length=1)
    kind: PythonMode
    code_sha256: str = Field(min_length=64, max_length=64)
    timeout_s: float = Field(gt=0)
    inputs: tuple[RowPythonMemberInput, ...] = ()
    seeded: bool = False


class RowPythonProgram(BaseModel):
    """One compiled unit: a member chain with one entry and one exit.

    ``slots`` names, in order, the input list each invocation slot receives:
    ``(kind, name)`` where kind is ``invariant`` or ``port``. ``outputs`` names
    the member outputs the exit returns, in order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    program_id: str = Field(min_length=1)
    entry_step_id: str = Field(min_length=1)
    exit_step_id: str = Field(min_length=1)
    members: tuple[RowPythonMember, ...] = Field(min_length=1)
    slots: tuple[RowInputSlot, ...] = ()
    outputs: tuple[str, ...] = ()

    def member(self, step_id: str) -> RowPythonMember | None:
        """The member with ``step_id``, or ``None`` when the program lacks it."""
        for member in self.members:
            if member.step_id == step_id:
                return member
        return None


class RowPythonPlacement(BaseModel):
    """The closed CPU placement the Python child runs on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    worker_id: str = Field(min_length=1)
    ipc_host_root: str = Field(min_length=1)
    ipc_container_root: str = Field(min_length=1)


class RowPythonRefusal(ValueError):
    """A plan refused before starting the child, with the repeat and step named."""


def validate_placement(placement: RowPythonPlacement) -> None:
    """Refuse a placement whose IPC roots are relative or the filesystem root."""
    for field, value in (
        ("ipc_host_root", placement.ipc_host_root),
        ("ipc_container_root", placement.ipc_container_root),
    ):
        if not value.startswith("/"):
            raise RowPythonRefusal(f"{field} must be an absolute path, got {value!r}")
        if value.strip("/") == "":
            raise RowPythonRefusal(f"{field} cannot be the filesystem root")


class PythonStepSink(Protocol):
    """The Python half of ``StepSink``; one terminal result per submit."""

    def submit(self, step: PythonStep) -> None:
        """Start a step without waiting; refuse past the credit cap."""
        ...

    async def next_result(self) -> StepResult:
        """Return the next finished Python step, in completion order."""
        ...

    def cancel(self, key: StepKey) -> None:
        """Ask for an early end; the step still yields one result."""
        ...

    async def close(self) -> None:
        """Release the child after every submitted step has settled."""
        ...


type RowPythonOwnerFactory = Callable[
    [RowRepeatPlan, RowPythonPlacement, Mapping[str, list[JsonValue]]],
    PythonStepSink,
]


def _unconfigured_owner(
    plan: RowRepeatPlan,
    placement: RowPythonPlacement,
    invariant_values: Mapping[str, list[JsonValue]],
) -> PythonStepSink:
    raise RowPythonRefusal(
        f"row repeat '{plan.authored_id}': no row Python owner backend is registered"
    )


_OWNER_FACTORY: RowPythonOwnerFactory = _unconfigured_owner


def register_row_python_owner(factory: RowPythonOwnerFactory) -> None:
    """Register the factory that creates the Python half of a job's step sink."""
    global _OWNER_FACTORY
    _OWNER_FACTORY = factory


def create_row_python_sink(
    plan: RowRepeatPlan,
    placement: RowPythonPlacement,
    invariant_values: Mapping[str, list[JsonValue]],
) -> PythonStepSink:
    """The controller's one call: validate the placement, then start the owner."""
    validate_placement(placement)
    return _OWNER_FACTORY(plan, placement, invariant_values)
