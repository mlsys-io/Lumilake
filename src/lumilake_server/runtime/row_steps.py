"""Messages between the per-row RepeatOp controller and whatever runs its steps."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import JsonValue

OUTSTANDING_CAP = 128
"""The shared outstanding-step budget for Python and chat calls in one job."""


@dataclass(frozen=True)
class StepKey:
    """Identity of one issued step, unique within a job."""

    generation: int
    repeat_id: str
    position: int
    attempt: int
    iteration: int
    step_id: str
    occurrence: int


@dataclass(frozen=True)
class StepMessage:
    role: str
    content: str


@dataclass(frozen=True)
class ChatStep:
    """One rendered chat call; the plan step holds its fixed model settings."""

    key: StepKey
    messages: tuple[StepMessage, ...]
    seed: int | None


@dataclass(frozen=True)
class PythonStep:
    """One Python call; inputs follow the ordered input slots of the plan step."""

    key: StepKey
    inputs: tuple[list[JsonValue], ...]
    seed: int | None = None


class StepOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class StepUsage:
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class StepResult:
    """The single terminal result of one submitted step."""

    key: StepKey
    outcome: StepOutcome
    value: list[JsonValue]
    usage: StepUsage | None
    error: str | None


class StepSink(Protocol):
    def submit(self, step: ChatStep | PythonStep) -> None:
        """Start a step without waiting for it."""
        ...

    async def next_result(self) -> StepResult:
        """Return the next finished step, in completion order."""
        ...

    def cancel(self, key: StepKey) -> None:
        """Ask for an early end; the step still yields one result."""
        ...

    async def close(self) -> None:
        """Release the resources after every submitted step has settled."""
        ...
