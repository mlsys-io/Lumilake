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

from lumilake_server.parser.constructs import LambdaDoc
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
    StepUsage,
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
    carry: JsonValue
    deadline: float
    iteration: int = 0
    values: dict[str, list[JsonValue]] = field(default_factory=dict)
    issued: set[str] = field(default_factory=set)
    occurrences: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _OpenCall:
    key: StepKey
    position: int


@dataclass(frozen=True)
class _DeferredStep:
    """A ready step held back by the outstanding-call cap."""

    position: int
    ordinal: int
    iteration: int
    step_id: str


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
        job_deadline: float | None = None,
    ) -> None:
        self._plan = plan
        self._sink = sink
        self._clock = clock
        self._invariants = invariants
        self._generation = generation
        self._job_deadline = job_deadline
        self._steps: dict[str, RowStep] = {step.step_id: step for step in plan.steps}
        self._outstanding = 0
        self._originals: list[JsonValue] = []
        self._keys: list[JsonValue] = []
        self._committed: list[JsonValue] = []
        self._queue: deque[int] = deque()
        self._active: dict[int, _Attempt] = {}
        self._open: dict[StepKey, _OpenCall] = {}
        self._ordinals: dict[int, int] = {}
        self._empty = False
        self._admitted = False
        self._issued_keys: set[StepKey] = set()
        self._settled_keys: set[StepKey] = set()
        self._ignored_keys: set[StepKey] = set()
        self._cancelled_keys: set[StepKey] = set()
        self._cancelled = False
        self._failed = False
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._charged_calls = 0
        self._deferred: deque[_DeferredStep] = deque()
        for step in plan.steps:
            if not isinstance(step.op, LambdaDoc):
                raise RowRepeatError(
                    f"repeat '{plan.authored_id}' step '{step.authored_id}':"
                    f" {type(step.op).__name__} is not yet supported in the row"
                    " controller; only LambdaOp steps run"
                )
            if step.condition is not None:
                raise RowRepeatError(
                    f"repeat '{plan.authored_id}' step '{step.authored_id}': a"
                    " condition is not yet supported in the row controller"
                )
        if plan.routes:
            route = plan.routes[0]
            raise RowRepeatError(
                f"repeat '{plan.authored_id}' router '{route.authored_id}': a"
                " routed body is not yet supported in the row controller"
            )
        reachable = _steps_reaching_output(plan)
        for step in plan.steps:
            if step.step_id not in reachable:
                raise RowRepeatError(
                    f"repeat '{plan.authored_id}' step '{step.authored_id}': the"
                    " step does not reach the output; a non-output observer is not"
                    " admitted in a row body"
                )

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
    def outstanding_calls(self) -> int:
        """Issued and unsettled calls (open, late or cancelled), the cap count."""
        return self._outstanding

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def usage(self) -> StepUsage:
        """Total usage of every settled call, live or late, charged once."""
        return StepUsage(
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
        )

    @property
    def charged_calls(self) -> int:
        return self._charged_calls

    def admit(self, rows: Sequence[JsonValue]) -> list[int]:
        """Validate the whole input list, then admit in input order.

        Returns the admitted positions in admission order. An empty list
        admits nothing and completes with an empty output.
        """
        if self._cancelled or self._failed:
            raise RowRepeatError(
                f"repeat '{self._plan.authored_id}': admission is closed"
            )
        if self._admitted:
            raise RowRepeatError(
                f"repeat '{self._plan.authored_id}': admit is called once per"
                " gather; this controller already admitted its input"
            )
        self._admitted = True
        self._originals = list(rows)
        self._empty = not self._originals
        self._keys = [self._input_key(pos, row) for pos, row in enumerate(rows)]
        self._check_unique_keys()
        self._committed = [None for _ in self._originals]
        self._queue = deque(range(len(self._originals)))
        return self._refill()

    def cancel(self) -> list[StepKey]:
        """Close admission first, fence every live attempt, request cancels.

        Every submitted step still yields its one result; a cancelled result
        is settled, charged and drained without changing row state. Returns
        the keys the sink was asked to cancel, in a stable order.
        """
        if self._cancelled:
            return []
        self._cancelled = True
        self._queue.clear()
        self._deferred.clear()
        self._active.clear()
        self._open.clear()
        outstanding = sorted(
            self._issued_keys - self._settled_keys,
            key=lambda k: (
                k.position,
                k.attempt,
                k.iteration,
                k.step_id,
                k.occurrence,
            ),
        )
        self._ignored_keys |= set(outstanding)
        self._cancelled_keys |= set(outstanding)
        for key in outstanding:
            self._sink.cancel(key)
        return outstanding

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

    def _fail(self, message: str) -> RowRepeatError:
        """Mark the repeat failed closed and return the error to raise."""
        self._failed = True
        return RowRepeatError(message)

    def _key_at(self, key: StepKey) -> JsonValue:
        if 0 <= key.position < len(self._keys):
            return self._keys[key.position]
        return None

    def _refill(self) -> list[int]:
        admitted: list[int] = []
        while self._queue and len(self._active) < self._plan.active_attempts:
            admitted.append(self._admit_next())
        return admitted

    def _admit_next(self) -> int:
        position = self._queue.popleft()
        ordinal = self._ordinals.get(position, 0)
        now = self._clock.now()
        if self._job_deadline is not None and now >= self._job_deadline:
            raise RowRepeatError(
                f"repeat '{self._plan.authored_id}' position {position}: job"
                f" deadline {self._job_deadline} reached before admission"
            )
        seconds = (
            self._plan.attempt_seconds[0]
            if ordinal == 0
            else self._plan.attempt_seconds[1]
        )
        deadline = now + seconds
        if self._job_deadline is not None:
            deadline = min(deadline, self._job_deadline)
        self._ordinals[position] = ordinal + 1
        attempt = _Attempt(
            position=position,
            key=self._keys[position],
            ordinal=ordinal,
            carry=self._originals[position],
            deadline=deadline,
        )
        self._active[position] = attempt
        self._release_ready(attempt)
        return position

    def next_deadline(self) -> float | None:
        """The earliest active attempt deadline, or None when none is active."""
        if not self._active:
            return None
        return min(attempt.deadline for attempt in self._active.values())

    def expire_due(self) -> list[int]:
        """Expire every active attempt whose deadline has passed.

        Call this only after every result already available has been fed to
        :meth:`on_result`: a completion observed at the same instant as the
        deadline wins the tie. Returns the positions admitted while refilling
        the freed logical slots.
        """
        if self._cancelled:
            return []
        now = self._clock.now()
        due = sorted(
            (
                (attempt.deadline, position)
                for position, attempt in self._active.items()
                if attempt.deadline <= now
            )
        )
        admitted: list[int] = []
        for deadline, position in due:
            attempt = self._active.get(position)
            if attempt is None or attempt.deadline != deadline:
                continue
            if self._job_deadline is not None and now >= self._job_deadline:
                raise RowRepeatError(
                    f"repeat '{self._plan.authored_id}' position {position} key"
                    f" {attempt.key!r}: attempt {attempt.ordinal} iteration"
                    f" {attempt.iteration}: job deadline {self._job_deadline}"
                    " reached"
                )
            self._expire(attempt)
            admitted.extend(self._refill())
        self._flush_deferred()
        return admitted

    def _expire(self, attempt: _Attempt) -> None:
        """Free the logical slot and requeue the original at the tail.

        Unissued continuations are discarded, the private state is dropped and
        the attempt ordinal advances on the next admission. Calls already
        issued stay open as late work and cannot change this row's state.
        """
        del self._active[attempt.position]
        for key, call in list(self._open.items()):
            if call.position == attempt.position and key.attempt == attempt.ordinal:
                del self._open[key]
                self._ignored_keys.add(key)
        self._deferred = deque(
            item
            for item in self._deferred
            if not (
                item.position == attempt.position
                and item.ordinal == attempt.ordinal
                and item.iteration == attempt.iteration
            )
        )
        self._queue.append(attempt.position)

    def _release_ready(self, attempt: _Attempt) -> None:
        for step in self._plan.steps:
            if step.step_id in attempt.issued:
                continue
            if not all(dep in attempt.values for dep in step.dependencies):
                continue
            self._issue(attempt, step)

    def _issue(self, attempt: _Attempt, step: RowStep) -> None:
        """Issue a ready step, or queue it behind earlier deferred steps."""
        if self._cancelled:
            return
        if self._deferred or self.outstanding_calls >= self._plan.outstanding_cap:
            already = any(
                item.position == attempt.position
                and item.ordinal == attempt.ordinal
                and item.iteration == attempt.iteration
                and item.step_id == step.step_id
                for item in self._deferred
            )
            if not already:
                self._deferred.append(
                    _DeferredStep(
                        position=attempt.position,
                        ordinal=attempt.ordinal,
                        iteration=attempt.iteration,
                        step_id=step.step_id,
                    )
                )
            return
        self._issue_now(attempt, step)

    def _issue_now(self, attempt: _Attempt, step: RowStep) -> None:
        occurrence = attempt.occurrences.get(step.step_id, 0)
        attempt.occurrences[step.step_id] = occurrence + 1
        key = StepKey(
            generation=self._generation,
            repeat_id=self._plan.plan_id,
            position=attempt.position,
            attempt=attempt.ordinal,
            iteration=attempt.iteration,
            step_id=step.step_id,
            occurrence=occurrence,
        )
        inputs = self._slot_values(attempt, step)
        attempt.issued.add(step.step_id)
        self._open[key] = _OpenCall(key=key, position=attempt.position)
        self._issued_keys.add(key)
        self._outstanding += 1
        self._sink.submit(PythonStep(key=key, inputs=inputs))

    def _flush_deferred(self) -> None:
        """Issue held-back steps in readiness order while credits remain."""
        while self._deferred and self.outstanding_calls < self._plan.outstanding_cap:
            item = self._deferred.popleft()
            attempt = self._active.get(item.position)
            if attempt is None:
                continue
            if attempt.ordinal != item.ordinal or attempt.iteration != item.iteration:
                continue
            step = self._steps[item.step_id]
            if step.step_id in attempt.issued:
                continue
            if not all(dep in attempt.values for dep in step.dependencies):
                continue
            self._issue_now(attempt, step)

    def _charge(self, result: StepResult) -> None:
        """Charge one settled call's usage once."""
        if result.usage is None:
            return
        self._charged_calls += 1
        self._prompt_tokens += result.usage.prompt_tokens
        self._completion_tokens += result.usage.completion_tokens

    def _slot_values(
        self, attempt: _Attempt, step: RowStep
    ) -> tuple[list[JsonValue], ...]:
        values: list[list[JsonValue]] = []
        for slot in step.inputs:
            if slot.kind == "invariant":
                values.append(list(self._invariants[slot.name]))
            elif slot.name == CARRY_PORT:
                values.append([attempt.carry])
            else:
                values.append(list(attempt.values[slot.name]))
        return tuple(values)

    def on_result(self, result: StepResult) -> list[int]:
        """Apply one finished step and refill every position it freed.

        A result whose key was never issued or already settled is a broken sink
        contract and raises. Returns the positions admitted while refilling.
        """
        key = result.key
        if key not in self._issued_keys:
            raise self._fail(
                f"repeat '{self._plan.authored_id}' result for unknown step"
                f" '{key.step_id}' at position {key.position}: no such step was"
                " issued"
            )
        if key in self._settled_keys:
            raise self._fail(
                f"repeat '{self._plan.authored_id}' result for step"
                f" '{key.step_id}' at position {key.position}: conflicting duplicate"
                " result for an already settled step"
            )
        if key in self._ignored_keys:
            self._settled_keys.add(key)
            self._ignored_keys.discard(key)
            self._outstanding -= 1
            self._charge(result)
            if result.outcome is StepOutcome.UNKNOWN and (
                key not in self._cancelled_keys
            ):
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {key.position} key"
                    f" {self._key_at(key)!r}: attempt {key.attempt} iteration"
                    f" {key.iteration} step '{key.step_id}': expired call returned"
                    f" UNKNOWN ({result.error or 'reply or usage unavailable'});"
                    " failing closed without resampling"
                )
            self._cancelled_keys.discard(key)
            self._flush_deferred()
            return []
        self._settled_keys.add(key)
        self._outstanding -= 1
        self._charge(result)
        if result.outcome is StepOutcome.UNKNOWN:
            self._open.pop(key, None)
            self._ignored_keys.discard(key)
            raise self._fail(
                f"repeat '{self._plan.authored_id}' position {key.position} key"
                f" {self._key_at(key)!r}: attempt {key.attempt} iteration"
                f" {key.iteration} step '{key.step_id}': ambiguous execution"
                f" ({result.error or 'reply or usage unavailable'}); failing closed"
                " without resampling"
            )
        call = self._open.pop(key)
        attempt = self._active.get(call.position)
        if (
            attempt is None
            or attempt.ordinal != key.attempt
            or attempt.iteration != key.iteration
            or key.generation != self._generation
            or key.repeat_id != self._plan.plan_id
        ):
            raise self._fail(
                f"repeat '{self._plan.authored_id}' result for step"
                f" '{key.step_id}' at position {key.position}: key fences do not"
                " match the current attempt"
            )
        step_id = key.step_id
        if step_id != self._output_step_id():
            if result.outcome is not StepOutcome.SUCCEEDED:
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" key {attempt.key!r}: attempt {attempt.ordinal} iteration"
                    f" {attempt.iteration} step '{step_id}' {result.outcome.value}"
                    + (f" ({result.error})" if result.error else "")
                )
            attempt.values[step_id] = list(result.value)
            self._release_ready(attempt)
            self._flush_deferred()
            return []
        stop = self._output_row(attempt, result)
        if stop:
            self._commit(attempt, row=result.value[0])
            admitted = self._refill()
            self._flush_deferred()
            return admitted
        if attempt.iteration + 1 >= self._plan.max_iter:
            raise self._fail(
                f"repeat '{self._plan.authored_id}' position {attempt.position} key"
                f" {attempt.key!r}: attempt {attempt.ordinal} iteration"
                f" {attempt.iteration} step '{result.key.step_id}' stop field"
                f" '{self._plan.until}' is false on the last allowed iteration of"
                f" max_iter {self._plan.max_iter}"
            )
        self._next_iteration(attempt, result.value[0])
        self._flush_deferred()
        return []

    def _next_iteration(self, attempt: _Attempt, row: JsonValue) -> None:
        """Retain the stopped row as carry and start the next iteration.

        The attempt ordinal and the attempt's deadline stay as they are.
        """
        attempt.carry = row
        attempt.iteration += 1
        attempt.values = {}
        attempt.issued = set()
        self._deferred = deque(
            item
            for item in self._deferred
            if not (
                item.position == attempt.position
                and item.ordinal == attempt.ordinal
                and item.iteration == attempt.iteration - 1
            )
        )
        self._release_ready(attempt)
        self._flush_deferred()

    def _output_step_id(self) -> str:
        return self._plan.output.port

    def _output_row(self, attempt: _Attempt, result: StepResult) -> bool:
        """Validate the output step's single row and return its stop flag."""
        where = (
            f"repeat '{self._plan.authored_id}' position {attempt.position} key"
            f" {attempt.key!r}: attempt {attempt.ordinal} iteration"
            f" {attempt.iteration} step '{result.key.step_id}'"
        )
        if result.outcome is not StepOutcome.SUCCEEDED:
            raise self._fail(
                f"{where} {result.outcome.value}"
                + (f" ({result.error})" if result.error else "")
            )
        if len(result.value) != 1:
            raise self._fail(
                f"{where} output must be exactly one row, got {len(result.value)}"
            )
        row = result.value[0]
        if not isinstance(row, dict):
            raise self._fail(f"{where} output row is not an object")
        if self._plan.until not in row:
            raise self._fail(
                f"{where} output row has no stop field '{self._plan.until}'"
            )
        stop = row[self._plan.until]
        if not isinstance(stop, bool):
            raise self._fail(
                f"{where} stop field '{self._plan.until}' must be a boolean"
            )
        if self._plan.key not in row:
            raise self._fail(f"{where} output row has no key '{self._plan.key}'")
        if _typed_identity(row[self._plan.key]) != _typed_identity(attempt.key):
            raise self._fail(
                f"{where} output row key changed from {attempt.key!r} to"
                f" {row[self._plan.key]!r}"
            )
        return stop

    def _commit(self, attempt: _Attempt, row: JsonValue) -> None:
        del self._active[attempt.position]
        self._committed[attempt.position] = row

    @property
    def committed(self) -> list[JsonValue]:
        """Committed rows by input position; None where not committed yet."""
        return list(self._committed)

    @property
    def output(self) -> list[JsonValue] | None:
        """The ordered committed list once every position committed, else None."""
        if not self.completed:
            return None
        if self._empty:
            return []
        return [row for row in self._committed if row is not None]

    @property
    def drained(self) -> bool:
        """No issued call is still unsettled (open, late or cancelled)."""
        return not (self._issued_keys - self._settled_keys)

    @property
    def completed(self) -> bool:
        """Every position committed, nothing queued, and every call drained."""
        if self._cancelled or self._failed:
            return False
        finished = self._empty or (
            bool(self._originals)
            and not self._active
            and not self._queue
            and not self._deferred
            and all(row is not None for row in self._committed)
        )
        return finished and self.drained


def _steps_reaching_output(plan: RowRepeatPlan) -> set[str]:
    """The private step ids that are ancestors of the output port."""
    by_id = {step.step_id: step for step in plan.steps}
    reaching: set[str] = set()
    pending: list[str] = []
    if plan.output.port in by_id:
        pending.append(plan.output.port)
    while pending:
        step_id = pending.pop()
        if step_id in reaching:
            continue
        reaching.add(step_id)
        for dep in by_id[step_id].dependencies:
            if dep not in reaching:
                pending.append(dep)
    return reaching


def _typed_identity(key: JsonValue) -> str:
    """A hashable identity that never coerces unlike key types together."""
    return json.dumps(
        [type(key).__name__, key],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
