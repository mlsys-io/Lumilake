"""The per-row RepeatOp controller: a deterministic state machine.

One controller runs one ``RowRepeatPlan`` at a gather boundary. It validates
the whole input list, admits up to ``active_attempts`` attempts in input order
and keeps the rest in a FIFO. Each admitted attempt runs the plan's body steps
on the private carry row of its key: a step is issued as soon as every private
port it reads has a value, and a freed attempt position is refilled at the
moment one individual step completes.
"""

import json
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import JsonValue

from lumilake_server.data_specs import (
    KeySeed,
    LiteralColumn,
    NodeColumn,
    NodeRead,
    PythonMode,
)
from lumilake_server.parser import keyed_seed
from lumilake_server.parser.constructs import ChatDoc, LambdaDoc
from lumilake_server.runtime.row_repeat_plan import (
    CARRY_PORT,
    RowRepeatPlan,
    RowStep,
    _chat_row_sources,
    chat_slot_refs,
)
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepMessage,
    StepOutcome,
    StepResult,
    StepSink,
    StepUsage,
)
from lumilake_server.runtime.scripts.seed_helpers import seed_drill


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
    chat_width: dict[str, int] = field(default_factory=dict)
    chat_rows: dict[str, list[StepKey]] = field(default_factory=dict)
    chat_messages: dict[str, tuple[tuple[StepMessage, ...], ...]] = field(
        default_factory=dict
    )
    chat_seeds: dict[str, list[int | None]] = field(default_factory=dict)
    routed: set[str] = field(default_factory=set)
    """Router private source step ids whose partition is settled and valid."""
    route_sources: set[str] = field(default_factory=set)
    """Router source step ids whose one-row mapping input was checked."""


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


@dataclass
class _ChatLane:
    """One rowwise chat step in flight: its row calls and their replies."""

    position: int
    step_id: str
    width: int
    issued: int = 0
    settled: int = 0
    replies: list[list[JsonValue] | None] = field(default_factory=list)
    keys: list[StepKey] = field(default_factory=list)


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
        self._chat_lanes: dict[tuple[int, int, int, str], _ChatLane] = {}
        self._chat_calls: dict[StepKey, tuple[int, int, int, str]] = {}
        self._chat_index: dict[StepKey, tuple[int, int, int, str, int]] = {}
        self._route_by_source: dict[str, tuple[str, ...]] = {
            route.source_port: tuple(branch.step_id for branch in route.branches)
            for route in plan.routes
        }
        self._selector_route: dict[str, str] = {
            branch.step_id: route.source_port
            for route in plan.routes
            for branch in route.branches
        }
        self._route_chats: dict[str, str] = {
            chat.step_id: chat.branch_port for chat in plan.route_chats
        }
        self._branch_selectors: set[str] = set(self._selector_route)
        for step in plan.steps:
            op = step.op
            if isinstance(op, ChatDoc):
                if op.rowwise_messages is not None:
                    _refuse_beside_rowwise_messages(plan, step, op)
                    if op.rowwise_messages.node is None:
                        raise RowRepeatError(
                            f"repeat '{plan.authored_id}' step"
                            f" '{step.authored_id}': rowwise_messages must name the"
                            " node it reads each row's conversation from"
                        )
                elif op.rowwise_template is None or not op.rowwise_columns:
                    raise RowRepeatError(
                        f"repeat '{plan.authored_id}' step '{step.authored_id}':"
                        f" {type(op).__name__} in a row controller must carry"
                        " rowwise_template and rowwise_columns, or rowwise_messages;"
                        " only rowwise chats run"
                    )
                if isinstance(op.rowwise_seed, KeySeed):
                    _check_keyed_chat_step(plan, step, op)
                if op.rowwise_columns and any(
                    isinstance(col, LiteralColumn) for col in op.rowwise_columns
                ):
                    raise RowRepeatError(
                        f"repeat '{plan.authored_id}' step '{step.authored_id}':"
                        " a literal rowwise column is not supported in the row"
                        " controller; use a port or invariant node"
                    )
            elif not isinstance(op, LambdaDoc):
                raise RowRepeatError(
                    f"repeat '{plan.authored_id}' step '{step.authored_id}':"
                    f" {type(op).__name__} is not yet supported in the row"
                    " controller; only LambdaOp and rowwise LLMChatOp steps run"
                )
            elif isinstance(op.seed, KeySeed):
                _check_keyed_lambda_step(plan, step, op)
            if step.condition is not None:
                raise RowRepeatError(
                    f"repeat '{plan.authored_id}' step '{step.authored_id}': a"
                    " condition is not yet supported in the row controller"
                )
        for route in plan.routes:
            if route.error_branch:
                raise RowRepeatError(
                    f"repeat '{plan.authored_id}' router '{route.authored_id}': an"
                    " error branch is not admitted in the row controller"
                )
        for step in plan.steps:
            depend_on_selector = [
                dep for dep in step.dependencies if dep in self._branch_selectors
            ]
            if not depend_on_selector:
                continue
            if isinstance(step.op, LambdaDoc):
                if step.op.mode is PythonMode.LIST:
                    continue
                if (
                    isinstance(step.op.seed, KeySeed)
                    and step.op.mode is PythonMode.ROW
                    and len(depend_on_selector) == 1
                    and _is_route_keyed_reader(step, depend_on_selector[0])
                ):
                    continue
                raise RowRepeatError(
                    f"repeat '{plan.authored_id}' step '{step.authored_id}': a"
                    " router branch reader must be a list-mode LambdaOp or a keyed"
                    " row-mode reader over one branch port"
                )
            if step.step_id in self._route_chats:
                if len(depend_on_selector) != 1:
                    raise RowRepeatError(
                        f"repeat '{plan.authored_id}' step '{step.authored_id}': a"
                        " route chat reads exactly one branch selector"
                    )
                continue
            raise RowRepeatError(
                f"repeat '{plan.authored_id}' step '{step.authored_id}': a routed"
                " body admits only list-mode LambdaOp readers and direct rowwise"
                " chats over a branch"
            )
        output_step = self._steps.get(plan.output.port)
        if output_step is None or not isinstance(output_step.op, LambdaDoc):
            authored = (
                output_step.authored_id if output_step is not None else plan.output.port
            )
            raise RowRepeatError(
                f"repeat '{plan.authored_id}' step '{authored}': the output step"
                " must be a LambdaOp; a chat step cannot finish the iteration"
            )
        reachable = _steps_reaching_output(plan)
        for step in plan.steps:
            if step.step_id in self._branch_selectors:
                continue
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
        self._chat_lanes.clear()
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
        for lane_id in list(self._chat_lanes):
            if lane_id[0] == attempt.position and lane_id[1] == attempt.ordinal:
                del self._chat_lanes[lane_id]
        self._queue.append(attempt.position)

    def _release_ready(self, attempt: _Attempt) -> None:
        for step in self._plan.steps:
            if step.step_id in attempt.issued:
                continue
            if not all(dep in attempt.values for dep in step.dependencies):
                continue
            if not self._route_ready(attempt, step):
                continue
            if step.step_id in self._route_chats:
                branch_port = self._route_chats[step.step_id]
                if attempt.values.get(branch_port) == []:
                    self._skip_route_chat(attempt, step)
                    continue
            route_port = _route_keyed_reader_port(step)
            if route_port is not None and attempt.values.get(route_port) == []:
                self._skip_route_chat(attempt, step)
                continue
            self._issue(attempt, step)

    def _route_ready(self, attempt: _Attempt, step: RowStep) -> bool:
        """Validate every router partition ``step`` reads; False while pending."""
        for dep in step.dependencies:
            if dep not in self._branch_selectors:
                continue
            source = self._selector_route[dep]
            if source in attempt.routed:
                continue
            if not all(
                selector in attempt.values for selector in self._route_by_source[source]
            ):
                return False
            self._check_partition_progress(attempt, source)
        return True

    def _check_route_source(self, attempt: _Attempt, source: str) -> None:
        """The route input is one live mapping before any selector is submitted."""
        if source in attempt.route_sources:
            return
        if source == CARRY_PORT:
            rows = [attempt.carry]
        else:
            rows = list(attempt.values.get(source, []))
        if len(rows) != 1 or not isinstance(rows[0], dict) or self._has_marker(rows):
            raise self._fail(
                f"repeat '{self._plan.authored_id}' position {attempt.position} key"
                f" {attempt.key!r}: router input '{source}' is not one live mapping"
            )
        attempt.route_sources.add(source)

    def _check_partition_progress(self, attempt: _Attempt, source: str) -> None:
        """Check one selector per branch: exactly one singleton, others empty.

        Fail as soon as the present branch rows already cannot form one row.
        """
        where = (
            f"repeat '{self._plan.authored_id}' position {attempt.position} key"
            f" {attempt.key!r} step '{source}'"
        )
        present = [
            selector
            for selector in self._route_by_source[source]
            if selector in attempt.values
        ]
        nonempty: list[str] = []
        for selector in present:
            value = list(attempt.values[selector])
            if value and self._has_marker(value):
                raise self._fail(
                    f"{where}: the router partition carries a failure marker"
                )
            if len(value) > 1:
                raise self._fail(
                    f"{where}: the router partition branch holds {len(value)} rows;"
                    " a router on a singleton row must produce one row or none"
                )
            if len(value) == 1:
                if not isinstance(value[0], dict):
                    raise self._fail(f"{where}: a router branch row is not an object")
                nonempty.append(selector)
        if len(nonempty) > 1:
            raise self._fail(
                f"{where}: the router partition must have exactly one branch row,"
                f" got {len(nonempty)}"
            )
        if len(present) == len(self._route_by_source[source]):
            if len(nonempty) != 1:
                raise self._fail(
                    f"{where}: the router partition must have exactly one branch row,"
                    f" got {len(nonempty)}"
                )
            attempt.routed.add(source)

    def _has_marker(self, values: Sequence[JsonValue]) -> bool:
        """Whether any value is a carried failure marker."""
        return any(
            isinstance(item, dict) and list(item) == ["_fail"] for item in values
        )

    def _skip_route_chat(self, attempt: _Attempt, step: RowStep) -> None:
        """Settle an empty branch chat locally with []; no credit or result."""
        attempt.issued.add(step.step_id)
        attempt.values[step.step_id] = []

    def _issue(self, attempt: _Attempt, step: RowStep) -> None:
        """Issue a ready step, or queue it behind earlier deferred steps."""
        if self._cancelled:
            return
        if step.step_id in self._branch_selectors:
            self._check_route_source(attempt, self._selector_route[step.step_id])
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
        if step.step_id in self._branch_selectors:
            self._check_route_source(attempt, self._selector_route[step.step_id])
        op = step.op
        if isinstance(op, ChatDoc):
            self._issue_chat(attempt, step, op)
            return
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
        seed: int | None = None
        if isinstance(op, LambdaDoc) and isinstance(op.seed, KeySeed):
            seed = self._derive_seed(attempt, step, op.seed, inputs[0])
        attempt.issued.add(step.step_id)
        self._open[key] = _OpenCall(key=key, position=attempt.position)
        self._issued_keys.add(key)
        self._outstanding += 1
        self._sink.submit(PythonStep(key=key, inputs=inputs, seed=seed))

    def _issue_chat(self, attempt: _Attempt, step: RowStep, op: ChatDoc) -> None:
        """Issue one ChatStep per rowwise row; an empty lane settles at once."""
        attempt.issued.add(step.step_id)
        if step.step_id in attempt.chat_rows:
            self._issue_chat_more(attempt, step)
            return
        refs = self._ref_values(attempt, step, op)
        keyed = isinstance(op.rowwise_seed, KeySeed)
        if op.rowwise_messages is not None:
            if keyed:
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': a keyed seed is not admitted"
                    " beside rowwise_messages"
                )
            messages = _chat_conversations(op, refs, step.authored_id)
            self._start_chat_lane(attempt, step, messages, [None] * len(messages))
            return
        columns = _chat_columns(op, refs, step.authored_id)
        width = max((len(values) for values in columns.values()), default=0)
        for label, values in columns.items():
            if len(values) not in (1, width):
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': column '{label}' has"
                    f" {len(values)} rows, expected 1 or {width}"
                )
        if width == 0:
            attempt.values[step.step_id] = []
            self._release_ready(attempt)
            self._flush_deferred()
            return
        seeds: list[int | None]
        if keyed:
            if width != 1:
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': a keyed chat needs one row, got"
                    f" {width}"
                )
            try:
                sampling = op.config.inference_spec()
            except ValueError as exc:
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': {exc}"
                ) from exc
            samples = sampling.get("n")
            if samples is not None and (isinstance(samples, bool) or samples != 1):
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': a keyed seed needs n 1, got"
                    f" {samples!r}"
                )
            beams = sampling.get("num_beams")
            if beams is not None and (isinstance(beams, bool) or beams > 1):
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': a keyed seed is not admitted with"
                    f" num_beams {beams!r}"
                )
            if sampling.get("use_beam_search"):
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': a keyed seed is not admitted with"
                    " beam search"
                )
            sources = _chat_row_sources(op)
            if len(sources) != 1:
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': a keyed chat reads exactly one"
                    f" row source, got {sources!r}"
                )
            port = step.inputs[0]
            if port.kind != "port":
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': a keyed chat reads one row source"
                    " port"
                )
            if port.name == CARRY_PORT:
                cells = [attempt.carry]
            else:
                cells = list(attempt.values.get(port.name, []))
            spec = op.rowwise_seed
            if not isinstance(spec, KeySeed):
                raise self._fail(
                    f"repeat '{self._plan.authored_id}' position {attempt.position}"
                    f" step '{step.authored_id}': rowwise_seed is not a key form"
                )
            chat_seed = self._derive_seed(attempt, step, spec, cells)
            seeds = [chat_seed]
        else:
            seeds = _chat_seeds(op, refs, width, step.authored_id)
        rendered_messages = []
        for index in range(width):
            row = {
                label: values[index] if len(values) > 1 else values[0]
                for label, values in columns.items()
            }
            header = tuple(
                StepMessage(
                    role="system",
                    content=_render_template(content, row, step.authored_id),
                )
                for content in (op.system_messages or ())
            )
            user = StepMessage(
                role="user",
                content=_render_template(
                    op.rowwise_template or "", row, step.authored_id
                ),
            )
            rendered_messages.append(header + (user,))
        self._start_chat_lane(attempt, step, rendered_messages, seeds)

    def _start_chat_lane(
        self,
        attempt: _Attempt,
        step: RowStep,
        messages: Sequence[tuple[StepMessage, ...]],
        seeds: list[int | None],
    ) -> None:
        """Open one lane over ``messages`` and issue its row calls."""
        width = len(messages)
        if width == 0:
            attempt.values[step.step_id] = []
            self._release_ready(attempt)
            self._flush_deferred()
            return
        attempt.chat_width[step.step_id] = width
        attempt.chat_rows[step.step_id] = []
        attempt.chat_messages[step.step_id] = tuple(messages)
        attempt.chat_seeds[step.step_id] = seeds
        lane = _ChatLane(
            position=attempt.position,
            step_id=step.step_id,
            width=width,
            replies=[None] * width,
        )
        lane_id = (attempt.position, attempt.ordinal, attempt.iteration, step.step_id)
        self._chat_lanes[lane_id] = lane
        self._issue_chat_more(attempt, step)

    def _issue_chat_more(self, attempt: _Attempt, step: RowStep) -> None:
        width = attempt.chat_width[step.step_id]
        lane_id = (attempt.position, attempt.ordinal, attempt.iteration, step.step_id)
        lane = self._chat_lanes[lane_id]
        while lane.issued < width:
            if self.outstanding_calls >= self._plan.outstanding_cap:
                if not any(
                    item.position == attempt.position
                    and item.ordinal == attempt.ordinal
                    and item.iteration == attempt.iteration
                    and item.step_id == step.step_id
                    for item in self._deferred
                ):
                    self._deferred.append(
                        _DeferredStep(
                            position=attempt.position,
                            ordinal=attempt.ordinal,
                            iteration=attempt.iteration,
                            step_id=step.step_id,
                        )
                    )
                return
            index = lane.issued
            key = StepKey(
                generation=self._generation,
                repeat_id=self._plan.plan_id,
                position=attempt.position,
                attempt=attempt.ordinal,
                iteration=attempt.iteration,
                step_id=step.step_id,
                occurrence=index,
            )
            lane.issued += 1
            lane.keys.append(key)
            attempt.chat_rows[step.step_id].append(key)
            self._chat_calls[key] = lane_id
            self._chat_index[key] = (*lane_id, index)
            self._open[key] = _OpenCall(key=key, position=attempt.position)
            self._issued_keys.add(key)
            self._outstanding += 1
            self._sink.submit(
                ChatStep(
                    key=key,
                    messages=attempt.chat_messages[step.step_id][index],
                    seed=attempt.chat_seeds[step.step_id][index],
                )
            )

    def _ref_values(
        self, attempt: _Attempt, step: RowStep, op: ChatDoc
    ) -> dict[str, list[JsonValue]]:
        """Each authored ref the chat step names to its slot value."""
        authored = list(op.inputs)
        for ref in chat_slot_refs(op):
            if ref not in authored:
                authored.append(ref)
        values: dict[str, list[JsonValue]] = {}
        for ref, slot in zip(authored, step.inputs, strict=True):
            if slot.kind == "invariant":
                values[ref] = list(self._invariants[slot.name])
            elif slot.name == CARRY_PORT:
                values[ref] = [attempt.carry]
            else:
                values[ref] = list(attempt.values.get(slot.name, []))
        return values

    def _derive_seed(
        self,
        attempt: _Attempt,
        step: RowStep,
        spec: KeySeed,
        cells: Sequence[JsonValue],
    ) -> int:
        """One keyed body invocation's seed from the checked source cell."""
        where = (
            f"repeat '{self._plan.authored_id}' position {attempt.position} key"
            f" {attempt.key!r} step '{step.authored_id}'"
        )
        if len(cells) != 1:
            raise self._fail(f"{where}: keyed seed needs one row, got {len(cells)}")
        cell = cells[0]
        parts = keyed_seed.key_parts(spec.key.path)
        try:
            value = seed_drill(
                cell, parts, f"{where} has no key at {spec.key.path!r}: %s"
            )
        except ValueError as exc:
            raise self._fail(f"{where}: {exc}") from exc
        if value is None:
            raise self._fail(
                f"{where}: keyed seed read a null key at {spec.key.path!r}"
            )
        if _typed_identity(value) != _typed_identity(attempt.key):
            raise self._fail(
                f"{where}: keyed seed source key {value!r} does not match the"
                f" admission key {attempt.key!r}"
            )
        if self._plan.job_seed is None:
            raise self._fail(f"{where}: the plan carries no job seed")
        return keyed_seed.keyed_seed(
            self._plan.job_seed,
            step.step_id,
            attempt.iteration + 1,
            [attempt.key, attempt.ordinal + 1],
        )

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
            if isinstance(step.op, ChatDoc):
                if step.step_id in attempt.issued:
                    lane_id = (
                        attempt.position,
                        attempt.ordinal,
                        attempt.iteration,
                        step.step_id,
                    )
                    lane = self._chat_lanes.get(lane_id)
                    if lane is None or lane.issued >= lane.width:
                        continue
                    before = lane.issued
                    self._issue_chat_more(attempt, step)
                    if lane.issued == before:
                        return
                    continue
            if step.step_id in attempt.issued:
                continue
            if not all(dep in attempt.values for dep in step.dependencies):
                continue
            if not self._route_ready(attempt, step):
                continue
            if step.step_id in self._route_chats:
                branch_port = self._route_chats[step.step_id]
                if attempt.values.get(branch_port) == []:
                    self._skip_route_chat(attempt, step)
                    self._release_ready(attempt)
                    continue
            route_port = _route_keyed_reader_port(step)
            if route_port is not None and attempt.values.get(route_port) == []:
                self._skip_route_chat(attempt, step)
                self._release_ready(attempt)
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
            self._chat_calls.pop(key, None)
            self._chat_index.pop(key, None)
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
        chat_lane_id = self._chat_calls.get(key)
        if chat_lane_id is not None:
            return self._settle_chat_row(key, chat_lane_id, result)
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
            if step_id in self._branch_selectors:
                self._check_partition_progress(attempt, self._selector_route[step_id])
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

    def _settle_chat_row(
        self,
        key: StepKey,
        lane_id: tuple[int, int, int, str],
        result: StepResult,
    ) -> list[int]:
        """Apply one row call's reply; finish the step when every row arrived."""
        self._settled_keys.add(key)
        self._outstanding -= 1
        self._charge(result)
        lane = self._chat_lanes.get(lane_id)
        position, ordinal, iteration, step_id = lane_id
        attempt = self._active.get(position)
        call = self._open.pop(key, None)
        if (
            call is None
            or lane is None
            or attempt is None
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
        if result.outcome is StepOutcome.UNKNOWN:
            raise self._fail(
                f"repeat '{self._plan.authored_id}' position {key.position} key"
                f" {self._key_at(key)!r}: attempt {key.attempt} iteration"
                f" {key.iteration} step '{key.step_id}': ambiguous execution"
                f" ({result.error or 'reply or usage unavailable'}); failing closed"
                " without resampling"
            )
        if result.outcome is not StepOutcome.SUCCEEDED:
            raise self._fail(
                f"repeat '{self._plan.authored_id}' position {attempt.position}"
                f" key {attempt.key!r}: attempt {attempt.ordinal} iteration"
                f" {attempt.iteration} step '{step_id}' {result.outcome.value}"
                + (f" ({result.error})" if result.error else "")
            )
        row_index = self._chat_index[key][-1]
        if result.value:
            row_value: JsonValue = (
                result.value[0] if len(result.value) == 1 else list(result.value)
            )
        else:
            row_value = ""
        lane.replies[row_index] = [row_value]
        lane.settled += 1
        if lane.issued < lane.width:
            step = self._steps[step_id]
            self._issue_chat_more(attempt, step)
        if lane.settled == lane.width:
            attempt.values[step_id] = [reply[0] for reply in lane.replies if reply]
            self._release_ready(attempt)
        self._flush_deferred()
        return []

    def _next_iteration(self, attempt: _Attempt, row: JsonValue) -> None:
        """Retain the stopped row as carry and start the next iteration.

        The attempt ordinal and the attempt's deadline stay as they are.
        """
        attempt.carry = row
        for lane_id in list(self._chat_lanes):
            if lane_id[0] == attempt.position and lane_id[1] == attempt.ordinal:
                del self._chat_lanes[lane_id]
        attempt.iteration += 1
        attempt.values = {}
        attempt.issued = set()
        attempt.chat_width = {}
        attempt.chat_rows = {}
        attempt.chat_messages = {}
        attempt.chat_seeds = {}
        attempt.routed = set()
        attempt.route_sources = set()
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


def _read_declared_path(
    value: list[JsonValue], path: str, where: str
) -> list[JsonValue]:
    """Read a declared ``items.output``-rooted path from a step's value list."""
    dotted = path
    if dotted == "items.output" or dotted == "":
        return list(value)
    if dotted.startswith("items.output."):
        dotted = dotted[len("items.output.") :]
    elif dotted.startswith("items.output["):
        dotted = dotted[len("items.output") :]
    parts = [part for part in re.split(r"[.\[\]]", dotted) if part]
    current: list[Any] = list(value)
    for part in parts:
        next_values: list[Any] = []
        for item in current:
            if isinstance(item, list):
                for nested in item:
                    if isinstance(nested, dict) and part in nested:
                        next_values.append(nested[part])
                    else:
                        raise RowRepeatError(f"{where}: path {path!r} has no {part!r}")
                continue
            if isinstance(item, dict) and part in item:
                next_values.append(item[part])
            elif isinstance(item, list):
                next_values.extend(item)
            else:
                raise RowRepeatError(f"{where}: path {path!r} has no {part!r}")
        current = next_values
    return current


def _chat_columns(
    op: ChatDoc, refs: Mapping[str, list[JsonValue]], step_id: str
) -> dict[str, list[JsonValue]]:
    """Each rowwise column's per-row values from its producer port."""
    columns: dict[str, list[JsonValue]] = {}
    for column in op.rowwise_columns or []:
        if not isinstance(column, NodeColumn):
            raise RowRepeatError(
                f"repeat step '{step_id}': literal rowwise columns are not supported"
            )
        if column.node not in refs:
            raise RowRepeatError(
                f"repeat step '{step_id}': column '{column.label}' reads unknown"
                f" node '{column.node}'"
            )
        values = _read_declared_path(
            refs[column.node],
            column.path or "",
            f"step '{step_id}' column '{column.label}'",
        )
        columns[column.label] = values
    return columns


def _refuse_beside_rowwise_messages(
    plan: RowRepeatPlan, step: RowStep, op: ChatDoc
) -> None:
    """Refuse the fields the ordinary lowering refuses beside the column."""
    beside: list[tuple[str, Any]] = [
        ("aggregate_table", op.aggregate_table),
        ("rowwise_template", op.rowwise_template),
        ("rowwise_columns", op.rowwise_columns),
        ("system_messages", op.system_messages),
        ("condition", op.condition),
        ("return_history", op.return_history or None),
        ("messages", op.messages),
        ("messages_ref", op.messages_ref),
        ("prompt", op.prompt),
    ]
    for name, value in beside:
        if value is None:
            continue
        raise RowRepeatError(
            f"repeat '{plan.authored_id}' step '{step.authored_id}':"
            f" {type(op).__name__} combines rowwise_messages with {name};"
            " the column supplies each row's whole conversation, so the field"
            " beside it would be ignored. Drop it, or drop the messages column."
        )


def _check_keyed_chat_step(plan: RowRepeatPlan, step: RowStep, op: ChatDoc) -> None:
    """Refuse a keyed chat the controller does not support before execution."""
    where = f"repeat '{plan.authored_id}' step '{step.authored_id}'"
    if op.rowwise_messages is not None:
        raise RowRepeatError(
            f"{where}: a keyed seed is not admitted beside rowwise_messages"
        )
    try:
        sampling = op.config.inference_spec()
    except ValueError as exc:
        raise RowRepeatError(f"{where}: {exc}") from exc
    samples = sampling.get("n")
    if samples is not None and (isinstance(samples, bool) or samples != 1):
        raise RowRepeatError(f"{where}: a keyed seed needs n 1, got {samples!r}")
    beams = sampling.get("num_beams")
    if beams is not None and (isinstance(beams, bool) or beams > 1):
        raise RowRepeatError(
            f"{where}: a keyed seed is not admitted with num_beams {beams!r}"
        )
    if sampling.get("use_beam_search"):
        raise RowRepeatError(f"{where}: a keyed seed is not admitted with beam search")
    sources = _chat_row_sources(op)
    if len(sources) != 1:
        raise RowRepeatError(
            f"{where}: a keyed chat reads exactly one row source, got {sources!r}"
        )
    if len(step.inputs) != 1 or step.inputs[0].kind != "port":
        raise RowRepeatError(f"{where}: a keyed chat reads one row source port")
    spec = op.rowwise_seed
    if not isinstance(spec, KeySeed) or spec.key.node != sources[0]:
        raise RowRepeatError(f"{where}: a keyed chat's seed must read its row source")


def _check_keyed_lambda_step(plan: RowRepeatPlan, step: RowStep, op: LambdaDoc) -> None:
    """Refuse a keyed Lambda the controller does not support before execution."""
    where = f"repeat '{plan.authored_id}' step '{step.authored_id}'"
    if op.mode is not PythonMode.ROW:
        raise RowRepeatError(
            f"{where}: a keyed seed needs a row-mode LambdaOp, got mode"
            f" '{op.mode.value}'"
        )
    if len(step.inputs) != 1 or step.inputs[0].kind != "port":
        raise RowRepeatError(f"{where}: a keyed LambdaOp takes one row input port")
    spec = op.seed
    if not isinstance(spec, KeySeed):
        raise RowRepeatError(f"{where}: a keyed LambdaOp needs a key form seed")
    if len(op.inputs) != 1 or spec.key.node != op.inputs[0]:
        raise RowRepeatError(
            f"{where}: a keyed LambdaOp's seed must read its sole row source"
        )


def _route_keyed_reader_port(step: RowStep) -> str | None:
    """The branch port a keyed row reader reads, or ``None`` for any other step."""
    op = step.op
    if not isinstance(op, LambdaDoc) or not isinstance(op.seed, KeySeed):
        return None
    if op.mode is not PythonMode.ROW:
        return None
    if len(step.inputs) != 1 or step.inputs[0].kind != "port":
        return None
    return step.inputs[0].name


def _is_route_keyed_reader(step: RowStep, selector: str) -> bool:
    """Whether a keyed row reader reads only one branch selector port."""
    port = _route_keyed_reader_port(step)
    return port == selector and step.dependencies == (selector,)


def _chat_conversations(
    op: ChatDoc,
    refs: Mapping[str, list[JsonValue]],
    step_id: str,
) -> list[tuple[StepMessage, ...]]:
    """Each row's whole conversation read from its rowwise_messages port."""
    column = op.rowwise_messages
    if column is None or column.node is None:
        raise RowRepeatError(f"repeat step '{step_id}': rowwise_messages needs a node")
    if column.node not in refs:
        raise RowRepeatError(
            f"repeat step '{step_id}': rowwise_messages reads unknown node"
            f" '{column.node}'"
        )
    values = _read_declared_path(
        refs[column.node],
        column.path or "items.output",
        f"step '{step_id}' rowwise_messages",
    )
    conversations: list[tuple[StepMessage, ...]] = []
    for index, value in enumerate(values):
        if not isinstance(value, list) or not value:
            raise RowRepeatError(
                f"repeat step '{step_id}': rowwise_messages row {index} must be a"
                " non-empty list of messages"
            )
        messages: list[StepMessage] = []
        for message in value:
            if not isinstance(message, dict):
                raise RowRepeatError(
                    f"repeat step '{step_id}': rowwise_messages row {index} message"
                    " must be an object with 'role' and 'content'"
                )
            extra = sorted(set(message) - {"role", "content"})
            if extra:
                raise RowRepeatError(
                    f"repeat step '{step_id}': rowwise_messages row {index} message"
                    f" has keys {extra} beside role and content; the whole"
                    " conversation is sent as it is, so name only role and"
                    " content"
                )
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                raise RowRepeatError(
                    f"repeat step '{step_id}': rowwise_messages row {index} message"
                    " must have string 'role' and 'content' fields"
                )
            messages.append(StepMessage(role=role, content=content))
        conversations.append(tuple(messages))
    return conversations


def _chat_seeds(
    op: ChatDoc,
    refs: Mapping[str, list[JsonValue]],
    width: int,
    step_id: str,
) -> list[int | None]:
    """The per-row seed of a rowwise chat, passed unchanged."""
    seed = op.rowwise_seed
    if seed is None:
        return [None] * width
    if not isinstance(seed, NodeRead) or isinstance(seed, KeySeed):
        raise RowRepeatError(
            f"repeat step '{step_id}': rowwise_seed must be a node read in the row"
            " controller"
        )
    if seed.node not in refs:
        raise RowRepeatError(
            f"repeat step '{step_id}': rowwise_seed reads unknown node '{seed.node}'"
        )
    values = _read_declared_path(refs[seed.node], seed.path, f"step '{step_id}' seed")
    if len(values) == 1 and width > 1:
        values = values * width
    if len(values) != width:
        raise RowRepeatError(
            f"repeat step '{step_id}': rowwise_seed has {len(values)} rows, expected"
            f" {width}"
        )
    out: list[int | None] = []
    for value in values:
        if isinstance(value, bool):
            raise RowRepeatError(f"repeat step '{step_id}': seed is a boolean")
        if isinstance(value, int):
            out.append(int(value))
        elif isinstance(value, float) and value.is_integer():
            out.append(int(value))
        elif value is None:
            out.append(None)
        else:
            raise RowRepeatError(
                f"repeat step '{step_id}': seed {value!r} is not an integer"
            )
    return out


def _coerce_text(value: Any) -> str:
    """The text FlowMesh gives a rowwise column value (graph_templates L322)."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


class _SafeDict(dict):
    """Unknown template fields stay as ``{name}`` (FlowMesh graph_templates L365)."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _render_template(template: str, row: Mapping[str, Any], step_id: str) -> str:
    """Render one rowwise chat prompt like FlowMesh ``format_map`` (L453)."""
    mapping = {label: _coerce_text(value) for label, value in row.items()}
    try:
        return template.format_map(_SafeDict(mapping))
    except (ValueError, IndexError) as exc:
        raise RowRepeatError(
            f"repeat step '{step_id}': rowwise_template cannot be rendered: {exc}"
        ) from exc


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
