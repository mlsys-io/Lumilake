"""The per-row RepeatOp controller: a deterministic state machine.

One controller runs one ``RowRepeatPlan`` at a gather boundary. It validates
the whole input list, admits up to ``active_attempts`` attempts in input order
and keeps the rest in a FIFO. Each admitted attempt runs the plan's body steps
on the private carry row of its key: a step is issued as soon as every private
port it reads has a value, and a freed attempt position is refilled at the
moment one individual step completes.
"""

import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import JsonValue

from lumilake_server.runtime.row_repeat_plan import (
    CARRY_PORT,
    RowRepeatPlan,
    RowStep,
)
from lumilake_server.runtime.row_steps import (
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
    StepSink,
)


class Clock(Protocol):
    """Monotonic time in seconds."""

    def now(self) -> float: ...


@dataclass
class _Attempt:
    """One admitted attempt and its private state."""

    position: int
    key: JsonValue
    ordinal: int
    iteration: int = 0
    values: dict[str, list[JsonValue]] = field(default_factory=dict)
    issued: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _OpenCall:
    key: StepKey
    position: int


class RowRepeatError(RuntimeError):
    """A row repeat refused or failed, naming repeat, position and step."""


class RowRepeatController:
    """Drives one ``RowRepeatPlan`` with a step sink and a clock."""

    def __init__(
        self,
        plan: RowRepeatPlan,
        sink: StepSink,
        clock: Clock,
        invariants: Mapping[str, list[JsonValue]],
        generation: int = 0,
    ) -> None:
        self._plan = plan
        self._sink = sink
        self._clock = clock
        self._invariants = invariants
        self._generation = generation
        self._originals: list[JsonValue] = []
        self._keys: list[JsonValue] = []
        self._committed: list[list[JsonValue] | None] = []
        self._queue: deque[int] = deque()
        self._active: dict[int, _Attempt] = {}
        self._open: dict[StepKey, _OpenCall] = {}
        self._ordinals: dict[int, int] = {}
        self._empty = False

    @property
    def active(self) -> int:
        return len(self._active)

    @property
    def queued(self) -> int:
        return len(self._queue)

    @property
    def open_calls(self) -> int:
        return len(self._open)

    @property
    def committed(self) -> list[list[JsonValue] | None]:
        return list(self._committed)

    @property
    def output(self) -> list[list[JsonValue]] | None:
        """The ordered committed list once every position committed, else None."""
        if not self.completed:
            return None
        if self._empty:
            return []
        return [row for row in self._committed if row is not None]

    @property
    def completed(self) -> bool:
        """Every position committed and nothing left queued or open."""
        finished = self._empty or (
            bool(self._originals)
            and not self._active
            and not self._queue
            and all(row is not None for row in self._committed)
        )
        return finished and not self._open

    def admit(self, rows: Sequence[JsonValue]) -> list[int]:
        """Validate the whole input list, then admit in input order.

        Returns the admitted positions in admission order. An empty list
        admits nothing and completes with an empty output.
        """
        self._originals = list(rows)
        self._empty = not self._originals
        self._keys = [self._input_key(pos, row) for pos, row in enumerate(rows)]
        self._check_unique_keys()
        self._committed = [None for _ in self._originals]
        self._queue = deque(range(len(self._originals)))
        return self._refill()

    def _input_key(self, position: int, row: JsonValue) -> JsonValue:
        if not isinstance(row, dict):
            raise RowRepeatError(
                f"repeat '{self._plan.authored_id}' position {position}: input row"
                " is not an object"
            )
        if self._plan.key not in row:
            raise RowRepeatError(
                f"repeat '{self._plan.authored_id}' position {position}: input row"
                f" has no key '{self._plan.key}'"
            )
        key = row[self._plan.key]
        if key is None:
            raise RowRepeatError(
                f"repeat '{self._plan.authored_id}' position {position}: input row"
                f" key '{self._plan.key}' is null"
            )
        return key

    def _check_unique_keys(self) -> None:
        seen: dict[str, int] = {}
        for position, key in enumerate(self._keys):
            identity = _typed_identity(key)
            earlier = seen.get(identity)
            if earlier is not None:
                raise RowRepeatError(
                    f"repeat '{self._plan.authored_id}' position {position}: input"
                    f" key '{self._plan.key}' duplicates position {earlier}"
                )
            seen[identity] = position

    def _refill(self) -> list[int]:
        admitted: list[int] = []
        while self._queue and len(self._active) < self._plan.active_attempts:
            admitted.append(self._admit_next())
        return admitted

    def _admit_next(self) -> int:
        position = self._queue.popleft()
        ordinal = self._ordinals.get(position, 0)
        self._ordinals[position] = ordinal + 1
        attempt = _Attempt(position=position, key=self._keys[position], ordinal=ordinal)
        self._active[position] = attempt
        self._release_ready(attempt)
        return position

    def _release_ready(self, attempt: _Attempt) -> None:
        for step in self._plan.steps:
            if step.step_id in attempt.issued:
                continue
            if not all(dep in attempt.values for dep in step.dependencies):
                continue
            self._issue(attempt, step)

    def _issue(self, attempt: _Attempt, step: RowStep) -> None:
        key = StepKey(
            generation=self._generation,
            repeat_id=self._plan.plan_id,
            position=attempt.position,
            attempt=attempt.ordinal,
            iteration=attempt.iteration,
            step_id=step.step_id,
            occurrence=0,
        )
        inputs = self._slot_values(attempt, step)
        attempt.issued.add(step.step_id)
        self._open[key] = _OpenCall(key=key, position=attempt.position)
        self._sink.submit(PythonStep(key=key, inputs=inputs))

    def _slot_values(
        self, attempt: _Attempt, step: RowStep
    ) -> tuple[list[JsonValue], ...]:
        values: list[list[JsonValue]] = []
        for slot in step.inputs:
            if slot.kind == "invariant":
                values.append(list(self._invariants[slot.name]))
            elif slot.name == CARRY_PORT:
                values.append([self._originals[attempt.position]])
            else:
                values.append(list(attempt.values[slot.name]))
        return tuple(values)

    def on_result(self, result: StepResult) -> list[int]:
        """Apply one finished step and refill every position it freed.

        Returns the positions admitted while refilling, in admission order.
        """
        call = self._open.pop(result.key, None)
        if call is None:
            return []
        attempt = self._active.get(call.position)
        if attempt is None:
            return []
        step_id = result.key.step_id
        if result.outcome is not StepOutcome.SUCCEEDED:
            raise RowRepeatError(
                f"repeat '{self._plan.authored_id}' position {attempt.position} key"
                f" {attempt.key!r}: attempt {attempt.ordinal} iteration"
                f" {attempt.iteration} step '{step_id}' {result.outcome.value}"
            )
        attempt.values[step_id] = list(result.value)
        if step_id == self._plan.output.port:
            del self._active[attempt.position]
            self._committed[attempt.position] = list(result.value)
            return self._refill()
        self._release_ready(attempt)
        return []


def _typed_identity(key: JsonValue) -> str:
    """A hashable identity that never coerces unlike key types together."""
    return json.dumps(
        [type(key).__name__, key],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
