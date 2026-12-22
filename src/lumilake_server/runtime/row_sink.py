"""The combined step sink for the per-row RepeatOp controller.

Chat steps go to the serve client and Python steps to the warm Python child.
Each side yields one result per submit; this sink returns them in completion
order, routes cancel to the side that owns the key, and closes both sides only
after every submitted step has settled.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from lumilake_server.runtime.row_python import PythonStepSink
from lumilake_server.runtime.row_serve import ServeChatSink
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepResult,
)


class StepSide(StrEnum):
    """Which half of the sink runs one submitted step."""

    CHAT = "chat"
    PYTHON = "python"


@dataclass(frozen=True)
class _ReaderFault:
    """A side reader died; delivered after results already received."""

    error: BaseException


class RowStepSink:
    """The ``StepSink`` that routes chat steps and Python steps to their sinks."""

    def __init__(
        self,
        chat: ServeChatSink | None,
        python_sink: Callable[[], PythonStepSink],
    ) -> None:
        self._chat = chat
        self._create_python = python_sink
        self._python: PythonStepSink | None = None
        self._side_by_key: dict[StepKey, StepSide] = {}
        self._results: asyncio.Queue[StepResult | _ReaderFault] = asyncio.Queue()
        self._fault: BaseException | None = None
        self._pumps: dict[StepSide, asyncio.Task[None]] = {}
        self._submitted = 0
        self._settled = 0
        self._closed = False
        self._release_error: BaseException | None = None

    @property
    def submitted(self) -> int:
        return self._submitted

    @property
    def settled(self) -> int:
        return self._settled

    @property
    def pumps(self) -> int:
        """Number of live side pumps; zero after close."""
        return len(self._pumps)

    def submit(self, step: ChatStep | PythonStep) -> None:
        if self._closed:
            raise RuntimeError("row step sink is closed")
        if self._release_error is not None:
            raise self._release_error
        if step.key in self._side_by_key:
            raise ValueError(f"row step {step.key} is already open")
        if isinstance(step, ChatStep):
            if self._chat is None:
                raise RuntimeError("row step sink has no chat side")
            self._ensure_pump(StepSide.CHAT)
            self._chat.submit(step)
            side = StepSide.CHAT
        else:
            sink = self._python_sink()
            self._ensure_pump(StepSide.PYTHON)
            sink.submit(step)
            side = StepSide.PYTHON
        self._side_by_key[step.key] = side
        self._submitted += 1

    def _python_sink(self) -> PythonStepSink:
        if self._python is None:
            self._python = self._create_python()
        return self._python

    async def release_python(self) -> None:
        """Close the Python side once its work has settled and detach it.

        The chat side, its pump and the shared result queue stay intact. A
        failed close keeps the Python side attached so ``close`` sees it again.
        """
        if self._closed:
            raise RuntimeError("row step sink is closed")
        if self._release_error is not None:
            raise self._release_error
        if self._submitted != self._settled or self._side_by_key:
            raise RuntimeError(
                "cannot release the Python side with unsettled row steps"
            )
        if not self._results.empty():
            raise RuntimeError("cannot release the Python side with buffered results")
        pump = self._pumps.get(StepSide.PYTHON)
        if pump is not None and pump.done():
            if pump.cancelled():
                raise RuntimeError("the Python pump ended unexpectedly")
            pump.result()
            raise RuntimeError("the Python pump ended unexpectedly")
        sink = self._python
        if sink is None:
            return
        try:
            if pump is not None:
                pump.cancel()
                try:
                    await pump
                except asyncio.CancelledError:
                    pass
                self._pumps.pop(StepSide.PYTHON, None)
            await sink.close()
        except BaseException as exc:
            self._release_error = exc
            raise
        self._python = None

    def _ensure_pump(self, side: StepSide) -> None:
        if side in self._pumps:
            return
        self._pumps[side] = asyncio.get_running_loop().create_task(self._pump(side))

    async def _pump(self, side: StepSide) -> None:
        try:
            while True:
                if side is StepSide.CHAT:
                    chat = self._chat
                    if chat is None:
                        return
                    result = await chat.next_result()
                else:
                    sink = self._python
                    if sink is None:
                        return
                    result = await sink.next_result()
                self._results.put_nowait(result)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            error = RuntimeError(
                f"row {side.value} reader failed: {type(exc).__name__}: {exc}"
            )
            error.__cause__ = exc
            self._results.put_nowait(_ReaderFault(error=error))

    async def next_result(self) -> StepResult:
        if self._fault is not None:
            raise self._fault
        item = await self._results.get()
        if isinstance(item, _ReaderFault):
            self._fault = item.error
            raise item.error
        if self._side_by_key.pop(item.key, None) is not None:
            self._settled += 1
        return item

    def cancel(self, key: StepKey) -> None:
        side = self._side_by_key.get(key)
        if side is StepSide.CHAT:
            if self._chat is not None:
                self._chat.cancel(key)
        elif side is StepSide.PYTHON and self._python is not None:
            self._python.cancel(key)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        errors: list[BaseException] = []
        try:
            if self._chat is not None:
                try:
                    await self._chat.close()
                except BaseException as exc:
                    errors.append(exc)
            if self._python is not None:
                try:
                    await self._python.close()
                except BaseException as exc:
                    errors.append(exc)
        finally:
            for task in self._pumps.values():
                task.cancel()
            for task in self._pumps.values():
                try:
                    await task
                except (asyncio.CancelledError, RuntimeError):
                    pass
            self._pumps.clear()
        if errors:
            raise errors[0]
        if self._submitted != self._settled or self._side_by_key:
            raise RuntimeError(
                "close called with"
                f" {self._submitted - self._settled} unsettled row steps"
            )
        if self._release_error is not None:
            raise self._release_error
