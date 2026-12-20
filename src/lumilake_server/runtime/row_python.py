"""Per-row Python steps in one warm child: the owner registration and factory.

A keyed ``RepeatOp`` runs its Python steps through one hardened Python task
living for the whole job. This module freezes the names the controller side
calls: the plan's compiled program table, the closed CPU placement, and the
owner factory that returns the Python half of ``StepSink``.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.runtime.row_steps import (
    PythonStep,
    StepKey,
    StepResult,
)

MAX_ROW_PYTHON_PROGRAMS = 256
"""The most compiled programs one repeat plan may hold."""
MAX_ROW_PYTHON_MEMBERS = 64
"""The most members one compiled program may hold."""


class RowPythonProgramKind(StrEnum):
    """How a compiled program feeds its member functions."""

    ROW = "row"
    LIST = "list"


class RowPythonMember(BaseModel):
    """One member function of a compiled program, with its fixed deadline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str = Field(min_length=1)
    authored_id: str = Field(min_length=1)
    fn_name: str = Field(min_length=1)
    kind: RowPythonProgramKind
    code_sha256: str = Field(min_length=64, max_length=64)
    timeout_s: float = Field(gt=0)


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
    slots: tuple[tuple[str, str], ...] = ()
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


class RowPythonOwner(Protocol):
    """What the controller side calls once per job to get its Python sink."""

    def create(
        self,
        plan: RowRepeatPlan,
        placement: RowPythonPlacement,
        invariant_values: Mapping[str, list[JsonValue]],
    ) -> PythonStepSink:
        """Bind one plan once; refuse incompatible plans before starting."""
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


def row_python_owner() -> RowPythonOwner:
    """The registered row Python owner the controller side calls."""
    return _RegisteredOwner()


@dataclass(frozen=True)
class _RegisteredOwner:
    """Adapts the registered factory to the :class:`RowPythonOwner` protocol."""

    def create(
        self,
        plan: RowRepeatPlan,
        placement: RowPythonPlacement,
        invariant_values: Mapping[str, list[JsonValue]],
    ) -> PythonStepSink:
        return _OWNER_FACTORY(plan, placement, invariant_values)
