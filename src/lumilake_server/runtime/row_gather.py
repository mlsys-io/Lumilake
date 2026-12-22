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
            fresh = [r for r in results if r.key not in journaled]
            now = self._clock.now()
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

        async def settle(results: list[StepResult]) -> None:
            nonlocal settled
            await commit_results(results)
            for index, result in enumerate(results):
                settled_keys.add(result.key)
                settled += 1
                try:
                    controller.on_result(result)
                except BaseException:
                    leftover.extend(results[index + 1 :])
                    raise
            await journal_commits()

        leftover: list[StepResult] = []

        async def collect() -> list[StepResult]:
            results: list[StepResult] = []
            while not pending.empty():
                results.append(pending.get_nowait())
            return results

        controller.admit(rows)
        reader: asyncio.Task[None] | None = None
        if rows:
            reader = asyncio.create_task(_pump_results(self._sink, pending))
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
                results = await _wait_results(pending, reader, timeout)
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
        except BaseException:
            outstanding = controller.cancel()
            while buffer.cancelled:
                self._sink.cancel(buffer.cancelled.popleft())
            await self._drain_outstanding(
                controller,
                pending,
                reader,
                sent=sent,
                settled_keys=settled_keys,
                leftover=leftover,
                outstanding=outstanding,
                commit_results=commit_results,
            )
            raise
        finally:
            if reader is not None and not reader.done():
                reader.cancel()
                try:
                    await reader
                except asyncio.CancelledError:
                    pass

    async def _drain_outstanding(
        self,
        controller: RowRepeatController,
        pending: asyncio.Queue[StepResult],
        reader: asyncio.Task[None] | None,
        sent: set[StepKey],
        settled_keys: set[StepKey],
        leftover: list[StepResult],
        outstanding: list[StepKey],
        commit_results: Callable[[list[StepResult]], Awaitable[None]],
    ) -> None:
        """Journal and settle every call still outstanding, once."""
        for key in outstanding:
            if key not in sent:
                settled_keys.add(key)
                try:
                    controller.on_result(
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
        queued = list(leftover)
        while True:
            queued.extend(await self._collect(pending))
            ready = [
                result
                for result in queued
                if result.key in sent and result.key not in settled_keys
            ]
            if ready:
                queued = [result for result in queued if result not in ready]
                try:
                    await commit_results(ready)
                except Exception:
                    return
                for result in ready:
                    settled_keys.add(result.key)
                    try:
                        controller.on_result(result)
                    except Exception:
                        continue
                continue
            if not any(key in sent and key not in settled_keys for key in outstanding):
                return
            if reader is None or reader.done():
                return
            try:
                result = await asyncio.wait_for(pending.get(), timeout=_POLL_S)
            except TimeoutError:
                continue
            queued.append(result)

    @staticmethod
    async def _collect(pending: asyncio.Queue[StepResult]) -> list[StepResult]:
        results: list[StepResult] = []
        while not pending.empty():
            results.append(pending.get_nowait())
        return results


async def _wait_results(
    pending: asyncio.Queue[StepResult],
    reader: asyncio.Task[None] | None,
    timeout: float,
) -> list[StepResult]:
    if reader is None or reader.done():
        await asyncio.sleep(timeout)
        return []
    waiter: asyncio.Task[StepResult] = asyncio.create_task(pending.get())
    done, _ = await asyncio.wait({waiter}, timeout=timeout)
    if waiter in done:
        return [waiter.result()]
    waiter.cancel()
    try:
        await waiter
    except asyncio.CancelledError:
        pass
    return []


async def _pump_results(sink: StepSink, queue: asyncio.Queue[StepResult]) -> None:
    while True:
        result = await sink.next_result()
        queue.put_nowait(result)
