"""Drive one gather: a row controller, a step sink and its deadlines.

The controller is synchronous and never awaits. This module owns the asyncio
loop around it: every step the controller submits goes to the sink, every
settled result returns to the controller, and an active attempt whose deadline
has passed is expired once every result already received has been applied.
"""

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import JsonValue

from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.row_repeat import (
    Clock,
    RowRepeatController,
    RowRepeatError,
)
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
    StepSink,
    StepUsage,
)

_POLL_S: Final = 0.05
"""The longest a loop iteration sleeps without a result or a deadline."""


class MonotonicClock:
    """The controller clock: monotonic seconds on the running event loop."""

    def now(self) -> float:
        return time.monotonic()


class _SubmitBuffer:
    """The sink the controller sees: collects its submits and cancels."""

    def __init__(self) -> None:
        self.pending: deque[ChatStep | PythonStep] = deque()
        self.cancelled: deque[StepKey] = deque()

    def submit(self, step: ChatStep | PythonStep) -> None:
        self.pending.append(step)

    async def next_result(self) -> StepResult:
        raise AssertionError("the controller never awaits its sink")

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        return None


class _ReaderFault:
    """The sink reader failed; delivered after every result already received."""

    def __init__(self, error: BaseException) -> None:
        self.error = error


@dataclass(frozen=True)
class GatherOutcome:
    """One gather's committed ordered rows and charged usage."""

    rows: list[JsonValue]
    usage: StepUsage
    issued_steps: int
    settled_steps: int


class GatherDriver:
    """Runs one ``RowRepeatPlan`` over validated rows through ``sink``."""

    def __init__(
        self,
        sink: StepSink,
        job_deadline: float | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._sink = sink
        self._job_deadline = job_deadline
        self._is_cancelled = is_cancelled
        self._clock = MonotonicClock() if clock is None else clock

    async def _check_cancelled(self) -> None:
        if self._is_cancelled is not None and await self._is_cancelled():
            raise RequestCancelledError("row gather cancelled")

    async def run(
        self,
        plan: RowRepeatPlan,
        rows: Sequence[JsonValue],
        invariants: Mapping[str, list[JsonValue]],
    ) -> GatherOutcome:
        """Run ``plan`` over ``rows`` and return its committed ordered output."""
        buffer = _SubmitBuffer()
        controller = RowRepeatController(
            plan,
            buffer,
            self._clock,
            invariants,
            generation=0,
            job_deadline=self._job_deadline,
        )
        results: asyncio.Queue[StepResult | _ReaderFault] = asyncio.Queue()
        issued = 0
        sent: set[StepKey] = set()
        settled: set[StepKey] = set()

        async def pump() -> None:
            try:
                while True:
                    results.put_nowait(await self._sink.next_result())
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                results.put_nowait(_ReaderFault(exc))

        def reader_error(item: _ReaderFault) -> RowRepeatError:
            return RowRepeatError(
                f"repeat '{plan.authored_id}': result reader failed"
                f" ({type(item.error).__name__}: {item.error})"
            )

        async def flush_submits() -> None:
            nonlocal issued
            while buffer.cancelled:
                self._sink.cancel(buffer.cancelled.popleft())
            while buffer.pending:
                step = buffer.pending.popleft()
                try:
                    self._sink.submit(step)
                except Exception as exc:
                    raise RowRepeatError(
                        f"repeat '{plan.authored_id}' position"
                        f" {step.key.position} step '{step.key.step_id}': submit"
                        f" refused ({type(exc).__name__}: {exc})"
                    ) from exc
                sent.add(step.key)
                issued += 1

        def apply(result: StepResult) -> None:
            if result.key in settled:
                return
            settled.add(result.key)
            controller.on_result(result)

        def take_ready() -> None:
            while True:
                try:
                    item = results.get_nowait()
                except asyncio.QueueEmpty:
                    return
                if isinstance(item, _ReaderFault):
                    raise reader_error(item)
                apply(item)

        async def next_item(timeout: float) -> StepResult | _ReaderFault | None:
            try:
                return await asyncio.wait_for(results.get(), timeout)
            except TimeoutError:
                return None

        async def drain(outstanding: list[StepKey]) -> None:
            """Settle every cancelled call, once, without changing row state."""
            for key in outstanding:
                if key not in sent:
                    try:
                        apply(
                            StepResult(
                                key=key,
                                outcome=StepOutcome.FAILED,
                                value=[],
                                usage=None,
                                error="cancelled before send",
                            )
                        )
                    except Exception:
                        continue
            owed = {key for key in outstanding if key in sent} - settled
            reader_dead = False
            while owed and not reader_dead:
                item = await next_item(_POLL_S)
                if item is None:
                    continue
                if isinstance(item, _ReaderFault):
                    reader_dead = True
                    break
                if item.key in owed:
                    try:
                        apply(item)
                    except Exception:
                        settled.add(item.key)
                    owed.discard(item.key)
            for key in sorted(owed, key=_key_order):
                try:
                    apply(
                        StepResult(
                            key=key,
                            outcome=StepOutcome.UNKNOWN,
                            value=[],
                            usage=None,
                            error="reader failed; reply and usage unavailable",
                        )
                    )
                except Exception:
                    continue

        controller.admit(rows)
        reader: asyncio.Task[None] | None = None
        if rows:
            reader = asyncio.create_task(pump())
        try:
            await flush_submits()
            while not controller.completed:
                await self._check_cancelled()
                take_ready()
                await flush_submits()
                if controller.completed:
                    break
                deadline = controller.next_deadline()
                timeout = (
                    _POLL_S
                    if deadline is None
                    else max(0.0, min(_POLL_S, deadline - self._clock.now()))
                )
                item = await next_item(timeout)
                if item is not None:
                    if isinstance(item, _ReaderFault):
                        raise reader_error(item)
                    apply(item)
                    take_ready()
                elif not controller.completed:
                    controller.expire_due()
                await flush_submits()
            output = controller.output
            if output is None:
                raise RuntimeError(
                    f"repeat '{plan.authored_id}' completed without an ordered output"
                )
            return GatherOutcome(
                rows=list(output),
                usage=controller.usage,
                issued_steps=issued,
                settled_steps=len(settled),
            )
        except BaseException:
            outstanding = controller.cancel()
            while buffer.cancelled:
                self._sink.cancel(buffer.cancelled.popleft())
            for step in buffer.pending:
                sent.discard(step.key)
            buffer.pending.clear()
            reader_dead = reader is not None and reader.done()
            if reader_dead:
                owed = {key for key in outstanding if key in sent} - settled
                for key in sorted(owed, key=_key_order):
                    try:
                        apply(
                            StepResult(
                                key=key,
                                outcome=StepOutcome.UNKNOWN,
                                value=[],
                                usage=None,
                                error="reader failed; reply and usage unavailable",
                            )
                        )
                    except Exception:
                        continue
            else:
                await drain(outstanding)
            raise
        finally:
            if reader is not None:
                reader.cancel()
                try:
                    await reader
                except asyncio.CancelledError:
                    pass


def _key_order(key: StepKey) -> tuple[int, int, int, str, int]:
    return (key.position, key.attempt, key.iteration, key.step_id, key.occurrence)
