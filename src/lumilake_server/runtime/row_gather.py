"""Drive one gather: controller, journaled sink and deadlines.

The controller is synchronous and never awaits. This module owns the asyncio
loop around it: every step the controller submits is first appended to the
journal, and every settled result is journaled with its actual usage before
the controller releases credits or successors. Expiry is driven by the
controller's own deadlines.
"""

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import JsonValue

from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.row_journal import (
    RowJournal,
    row_commit_record,
    step_issue_record,
    step_result_record,
)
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


class MonotonicClock:
    """The controller clock: monotonic seconds on the running event loop."""

    def now(self) -> float:
        return time.monotonic()


class _SubmitBuffer:
    """The sink the controller sees: collects submits for the driver to send."""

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
        journal: RowJournal,
        job_deadline: float | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._sink = sink
        self._journal = journal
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
        buffer = _SubmitBuffer()
        controller = RowRepeatController(
            plan,
            buffer,
            self._clock,
            invariants,
            generation=0,
            job_deadline=self._job_deadline,
        )
        issued = 0
        settled = 0
        started: dict[StepKey, float] = {}
        sent: set[StepKey] = set()
        journaled: set[StepKey] = set()
        settled_keys: set[StepKey] = set()
        committed_journaled: set[int] = set()
        pending: asyncio.Queue[StepResult] = asyncio.Queue()
        in_hand: dict[StepKey, StepResult] = {}
        storage_failed = False
        fault: BaseException | None = None

        async def flush_submits() -> None:
            nonlocal issued
            batch: list[ChatStep | PythonStep] = []
            while buffer.pending:
                batch.append(buffer.pending.popleft())
            for step in batch:
                await self._journal.append(step_issue_record(step, now=time.time()))
            if batch:
                await self._journal.wait_committed(self._journal.barrier())
            while buffer.cancelled:
                self._sink.cancel(buffer.cancelled.popleft())
            for step in batch:
                started[step.key] = self._clock.now()
                try:
                    self._sink.submit(step)
                except Exception as exc:
                    raise RowRepeatError(
                        f"repeat '{plan.authored_id}' position {step.key.position}"
                        f" step '{step.key.step_id}': submit refused"
                        f" ({type(exc).__name__}: {exc})"
                    ) from exc
                sent.add(step.key)
                issued += 1

        async def commit_results(results: list[StepResult]) -> None:
            nonlocal storage_failed, fault
            fresh = [r for r in results if r.key not in journaled]
            now = self._clock.now()
            try:
                for result in fresh:
                    elapsed = now - started.get(result.key, now)
                    await self._journal.append(
                        step_result_record(
                            result,
                            elapsed_s=elapsed,
                            late=controller.is_late(result.key),
                            now=time.time(),
                        )
                    )
                if fresh:
                    await self._journal.wait_committed(self._journal.barrier())
            except Exception as exc:
                storage_failed = True
                if fault is None:
                    fault = exc
                raise
            journaled.update(r.key for r in fresh)

        async def journal_commits() -> None:
            fresh = [
                position
                for position, row in enumerate(controller.committed)
                if row is not None and position not in committed_journaled
            ]
            for position in fresh:
                row = controller.committed[position]
                await self._journal.append(
                    row_commit_record(
                        plan_id=plan.plan_id,
                        position=position,
                        row=row,
                        now=time.time(),
                    )
                )
            if fresh:
                await self._journal.wait_committed(self._journal.barrier())
                committed_journaled.update(fresh)

        def apply(result: StepResult) -> None:
            nonlocal settled
            in_hand.pop(result.key, None)
            settled_keys.add(result.key)
            settled += 1
            controller.on_result(result)

        async def settle(results: list[StepResult]) -> None:
            await commit_results(results)
            for result in results:
                apply(result)
            await journal_commits()

        async def collect() -> list[StepResult]:
            fresh: list[StepResult] = []
            while not pending.empty():
                result = pending.get_nowait()
                if result.key in in_hand or result.key in settled_keys:
                    raise RowRepeatError(
                        f"repeat '{plan.authored_id}' result for step"
                        f" '{result.key.step_id}' at position {result.key.position}:"
                        " duplicate delivery for a received step"
                    )
                in_hand[result.key] = result
                fresh.append(result)
            return fresh

        controller.admit(rows)
        reader: asyncio.Task[None] | None = None
        if rows:
            reader = asyncio.create_task(_pump_results(self._sink, pending))
        storage_wake = asyncio.Event()
        try:
            await flush_submits()
            while not controller.completed:
                await self._check_cancelled()
                results = await collect()
                if results:
                    await settle(results)
                    await flush_submits()
                    continue
                deadline = controller.next_deadline()
                timeout = (
                    _POLL_S
                    if deadline is None
                    else max(0.0, min(_POLL_S, deadline - self._clock.now()))
                )
                results = await self._wait_results(
                    pending, reader, timeout, storage_wake
                )
                results.extend(await collect())
                if results:
                    await settle(results)
                elif not controller.completed:
                    controller.expire_due()
                await flush_submits()
            await self._journal.flush()
            output = controller.output
            if output is None:
                raise RuntimeError(
                    f"repeat '{plan.authored_id}' completed without an ordered output"
                )
            return GatherOutcome(
                rows=list(output),
                usage=controller.usage,
                issued_steps=issued,
                settled_steps=settled,
            )
        except BaseException as exc:
            if fault is not None and not isinstance(exc, asyncio.CancelledError):
                exc = fault
            outstanding = controller.cancel()
            while buffer.cancelled:
                self._sink.cancel(buffer.cancelled.popleft())
            await self._drain_outstanding(
                controller,
                pending,
                reader,
                sent=sent,
                settled_keys=settled_keys,
                in_hand=in_hand,
                journaled=journaled,
                outstanding=outstanding,
                commit_results=commit_results,
                apply=apply,
                storage_failed=storage_failed,
            )
            if exc is not None and exc is not fault:
                raise exc
            raise
        finally:
            await _stop_reader(reader)

    async def _drain_outstanding(
        self,
        controller: RowRepeatController,
        pending: asyncio.Queue[StepResult],
        reader: asyncio.Task[None] | None,
        sent: set[StepKey],
        settled_keys: set[StepKey],
        in_hand: dict[StepKey, StepResult],
        journaled: set[StepKey],
        outstanding: list[StepKey],
        commit_results: Callable[[list[StepResult]], Awaitable[None]],
        apply: Callable[[StepResult], None],
        storage_failed: bool,
    ) -> None:
        """Journal and settle every call still outstanding, once."""
        for key in outstanding:
            if key in sent or key in settled_keys:
                continue
            result = StepResult(
                key=key,
                outcome=StepOutcome.FAILED,
                value=[],
                usage=None,
                error="cancelled before send",
            )
            try:
                apply(result)
            except Exception:
                continue
        while True:
            await self._receive(pending, in_hand, settled_keys)
            owed = [
                key for key in outstanding if key in sent and key not in settled_keys
            ]
            uncommitted = [
                in_hand[key] for key in owed if key in in_hand and key not in journaled
            ]
            if uncommitted and not storage_failed:
                try:
                    await commit_results(uncommitted)
                except Exception:
                    pass
            ready = [
                in_hand[key]
                for key in owed
                if key in in_hand and (key in journaled or storage_failed)
            ]
            for result in ready:
                try:
                    apply(result)
                except Exception:
                    continue
            owed = [
                key for key in outstanding if key in sent and key not in settled_keys
            ]
            if not owed:
                return
            if storage_failed or reader is None or reader.done():
                for key in owed:
                    if key not in in_hand:
                        continue
                    result = in_hand.pop(key)
                    try:
                        apply(result)
                    except Exception:
                        continue
                return
            try:
                result = await asyncio.wait_for(pending.get(), timeout=_POLL_S)
            except TimeoutError:
                continue
            self._receive_one(result, in_hand, settled_keys)

    @staticmethod
    def _receive_one(
        result: StepResult,
        in_hand: dict[StepKey, StepResult],
        settled_keys: set[StepKey],
    ) -> None:
        if result.key in in_hand or result.key in settled_keys:
            return
        in_hand[result.key] = result

    @staticmethod
    async def _receive(
        pending: asyncio.Queue[StepResult],
        in_hand: dict[StepKey, StepResult],
        settled_keys: set[StepKey],
    ) -> None:
        while not pending.empty():
            result = pending.get_nowait()
            if result.key in in_hand or result.key in settled_keys:
                continue
            in_hand[result.key] = result

    @staticmethod
    async def _collect(pending: asyncio.Queue[StepResult]) -> list[StepResult]:
        results: list[StepResult] = []
        while not pending.empty():
            results.append(pending.get_nowait())
        return results

    async def _wait_results(
        self,
        pending: asyncio.Queue[StepResult],
        reader: asyncio.Task[None] | None,
        timeout: float,
        wake: asyncio.Event,
    ) -> list[StepResult]:
        if reader is None or reader.done():
            await asyncio.sleep(timeout)
            return []
        waiter = asyncio.ensure_future(pending.get())
        waker = asyncio.ensure_future(wake.wait())
        try:
            done, _ = await asyncio.wait(
                {waiter, waker},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in (waiter, waker):
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
        if waiter in done and not waiter.cancelled():
            return [waiter.result()]
        return []


async def _stop_reader(reader: asyncio.Task[None] | None) -> None:
    if reader is None or reader.done():
        return
    reader.cancel()
    try:
        await reader
    except asyncio.CancelledError:
        pass


async def _pump_results(sink: StepSink, queue: asyncio.Queue[StepResult]) -> None:
    while True:
        result = await sink.next_result()
        queue.put_nowait(result)
