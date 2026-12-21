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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import JsonValue

from lumilake_server.runtime.row_journal import (
    RowJournal,
    step_issue_record,
    step_result_record,
)
from lumilake_server.runtime.row_repeat import RowRepeatController
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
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
        *,
        job_deadline: float | None = None,
    ) -> None:
        self._sink = sink
        self._journal = journal
        self._job_deadline = job_deadline
        self._clock = MonotonicClock()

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

        async def flush_submits() -> None:
            nonlocal issued
            while buffer.pending:
                step = buffer.pending.popleft()
                await self._journal.append(step_issue_record(step, now=time.time()))
                started[step.key] = self._clock.now()
                self._sink.submit(step)
                issued += 1
            while buffer.cancelled:
                self._sink.cancel(buffer.cancelled.popleft())

        async def settle(result: StepResult) -> None:
            nonlocal settled
            elapsed = self._clock.now() - started.get(result.key, self._clock.now())
            await self._journal.append(
                step_result_record(result, elapsed_s=elapsed, now=time.time())
            )
            settled += 1
            controller.on_result(result)

        controller.admit(rows)
        await flush_submits()
        pending: asyncio.Task[StepResult] | None = None
        try:
            while not controller.completed:
                if pending is None:
                    pending = asyncio.create_task(self._sink.next_result())
                deadline = controller.next_deadline()
                timeout = (
                    _POLL_S
                    if deadline is None
                    else max(0.0, min(_POLL_S, deadline - self._clock.now()))
                )
                done, _ = await asyncio.wait({pending}, timeout=timeout)
                if pending in done:
                    task = pending
                    pending = None
                    await settle(task.result())
                else:
                    now_done, _ = await asyncio.wait({pending}, timeout=0)
                    if pending in now_done:
                        task = pending
                        pending = None
                        await settle(task.result())
                    else:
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
            if pending is not None:
                pending.cancel()
                try:
                    await pending
                except (asyncio.CancelledError, RuntimeError):
                    pass
            controller.cancel()
            while buffer.cancelled:
                self._sink.cancel(buffer.cancelled.popleft())
            raise
