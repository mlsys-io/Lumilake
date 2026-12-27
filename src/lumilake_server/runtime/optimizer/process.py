"""Warm optimizer process: one spawned process shared by local schedule calls.

Plugins are installed once at process start, with no job token. The process
serves one request at a time; each request sets its own bearer token and resets
it after the call. The process is killed on timeouts and cancellation; the next
call starts a fresh process.
"""

import asyncio
import math
import multiprocessing as mp
import threading
import time
import traceback
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from typing import Any

from lumilake import envs
from lumilake.log import Logger, init_child_logger
from lumilake_hook import DataProfileResultRow, Schedule, WorkerProfile
from lumilake_server.hooks.security import runtime_token_var
from lumilake_server.runtime import optimizer as optimizers
from lumilake_server.runtime.optimizer.plugins import install_plugins_sync
from lumilake_server.runtime.runtime_graph import RuntimeGraph

_WAIT_STEP_SECONDS = 0.2
_LOCK_POLL_SECONDS = 0.01


def optimizer_call_timeout_s() -> float:
    raw = envs.LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 60.0
    if not math.isfinite(value) or value <= 0:
        return 60.0
    return value


@dataclass(frozen=True)
class WarmRequest:
    tag: int
    optimizer_type: str
    runtime_graph: RuntimeGraph
    worker_names: list[str]
    worker_profiles: Mapping[str, WorkerProfile]
    data_profile_results: Mapping[str, Sequence[DataProfileResultRow]] | None
    bearer_token: str | None


@dataclass(frozen=True)
class WarmReply:
    tag: int
    schedule: Schedule | None = None
    error: str = ""
    traceback: str = ""


def _child_main(conn: Connection) -> None:
    install_plugins_sync()
    conn.send(None)
    while True:
        try:
            request: WarmRequest | None = conn.recv()
        except EOFError:
            return
        if request is None:
            return
        handle = runtime_token_var.set(request.bearer_token)
        try:
            optimizer = optimizers.create_optimizer(
                optimizer_type=request.optimizer_type
            )
            schedule = optimizer.generate_schedule(
                request.runtime_graph,
                request.worker_names,
                request.worker_profiles,
                request.data_profile_results,
            )
        except Exception as exc:
            conn.send(
                WarmReply(
                    tag=request.tag,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                )
            )
        else:
            conn.send(WarmReply(tag=request.tag, schedule=schedule))
        finally:
            runtime_token_var.reset(handle)


def _wait_ready(conn: Connection, sentinel: Any) -> list[Any]:
    try:
        return wait([conn, sentinel], timeout=_WAIT_STEP_SECONDS)
    except (OSError, ValueError) as exc:
        raise OptimizerProcessUnavailable(
            "optimizer process connection closed"
        ) from exc


class OptimizerProcessUnavailable(RuntimeError):
    """The warm process died, timed out or was stopped during a call."""


class OptimizerProcess:
    """Owns one warm optimizer process; one schedule call runs at a time.

    Callers await from more than one event loop, so the call lock is a thread
    lock rather than an asyncio one.
    """

    def __init__(self, logger: Logger) -> None:
        self._logger = logger
        self._call_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._process: BaseProcess | None = None
        self._conn: Connection | None = None
        self._next_tag = 0
        self._generation = 0
        self._warm_failure_at: float | None = None

    @asynccontextmanager
    async def _exclusive_call(self) -> AsyncIterator[None]:
        while not self._call_lock.acquire(blocking=False):
            await asyncio.sleep(_LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            self._call_lock.release()

    def _ensure_started(self, generation: int) -> tuple[BaseProcess, Connection]:
        """Start the warm process unless a ``stop()`` since ``generation`` fences it."""
        if self._process is not None and self._conn is not None:
            if not self._process.is_alive():
                self.stop()
                with self._state_lock:
                    generation = self._generation
            else:
                return self._process, self._conn
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        process = ctx.Process(target=_child_main, args=(child_conn,), daemon=True)
        process.start()
        child_conn.close()
        with self._state_lock:
            stopped = generation != self._generation
            if not stopped:
                self._process = process
                self._conn = parent_conn
        if stopped:
            self._kill(process, parent_conn)
            raise OptimizerProcessUnavailable(
                "optimizer process was stopped while starting"
            )
        try:
            ready: Any = parent_conn.recv()
        except (EOFError, OSError) as exc:
            if generation != self._generation:
                self._kill(process, parent_conn)
                raise OptimizerProcessUnavailable(
                    "optimizer process was stopped while starting"
                ) from exc
            raise OptimizerProcessUnavailable(
                "optimizer process exited before becoming ready "
                f"(exitcode={process.exitcode})"
            ) from exc
        if generation != self._generation:
            self._kill(process, parent_conn)
            raise OptimizerProcessUnavailable(
                "optimizer process was stopped while starting"
            )
        if ready is not None:
            raise OptimizerProcessUnavailable(
                "optimizer process sent an invalid ready message"
            )
        self._logger.info("Warm optimizer process started (pid=%s)", process.pid)
        return process, parent_conn

    @staticmethod
    def _kill(process: BaseProcess, conn: Connection) -> None:
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        else:
            process.join(timeout=0)
        try:
            conn.close()
        except OSError:
            pass

    def stop(self) -> None:
        """Kill the warm process. Safe to call more than once."""
        with self._state_lock:
            self._generation += 1
            process, conn = self._process, self._conn
            self._process = None
            self._conn = None
        if process is None or conn is None:
            return
        pid = process.pid
        self._kill(process, conn)
        self._logger.info("Warm optimizer process stopped (pid=%s)", pid)

    async def warm_start(self) -> None:
        """Start the warm process ahead of the first call, under the call lock.

        A start that does not finish within the optimizer call timeout is
        stopped and raises. A failure is recorded so a schedule call waiting
        behind it counts the wait against its own timeout.
        """
        async with self._exclusive_call():
            try:
                async with asyncio.timeout(optimizer_call_timeout_s()):
                    await asyncio.to_thread(self._ensure_started, self._generation)
            except TimeoutError as exc:
                self._warm_failure_at = time.monotonic()
                self.stop()
                raise OptimizerProcessUnavailable(
                    "optimizer process start timed out after "
                    f"{optimizer_call_timeout_s():.1f}s"
                ) from exc
            except Exception:
                self._warm_failure_at = time.monotonic()
                self.stop()
                raise
            except BaseException:
                self.stop()
                raise

    async def generate_schedule(
        self,
        optimizer_type: str,
        runtime_graph: RuntimeGraph,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
        bearer_token: str | None = None,
        timeout_s: float | None = None,
    ) -> Schedule:
        call_started = time.monotonic()
        async with self._exclusive_call():
            if timeout_s is None:
                timeout_s = optimizer_call_timeout_s()
            failed_warm = self._warm_failure_at
            if failed_warm is not None and failed_warm > call_started:
                timeout_s -= failed_warm - call_started
            reply_read = False
            try:
                async with asyncio.timeout(timeout_s):
                    process, conn = await asyncio.to_thread(
                        self._ensure_started, self._generation
                    )
                    self._next_tag += 1
                    tag = self._next_tag
                    try:
                        conn.send(
                            WarmRequest(
                                tag=tag,
                                optimizer_type=optimizer_type,
                                runtime_graph=runtime_graph,
                                worker_names=worker_names,
                                worker_profiles=worker_profiles,
                                data_profile_results=data_profile_results,
                                bearer_token=bearer_token,
                            )
                        )
                    except OSError as exc:
                        raise OptimizerProcessUnavailable(
                            "optimizer process died before receiving its request "
                            f"(pid={process.pid} exitcode={process.exitcode})"
                        ) from exc
                    while True:
                        ready = await asyncio.to_thread(
                            _wait_ready, conn, process.sentinel
                        )
                        if conn in ready:
                            try:
                                payload: Any = conn.recv()
                            except (EOFError, OSError) as exc:
                                raise OptimizerProcessUnavailable(
                                    "optimizer process died while sending its reply "
                                    f"(pid={process.pid}"
                                    f" exitcode={process.exitcode})"
                                ) from exc
                            reply_read = True
                            break
                        if process.sentinel in ready or not process.is_alive():
                            raise OptimizerProcessUnavailable(
                                "optimizer process died "
                                f"(pid={process.pid} exitcode={process.exitcode})"
                            )
                    if not isinstance(payload, WarmReply) or payload.tag != tag:
                        reply_read = False
                        raise OptimizerProcessUnavailable(
                            "optimizer process sent a reply for another request"
                        )
                    if payload.schedule is None:
                        tb = payload.traceback.strip()
                        error = payload.error or "unknown error"
                        raise RuntimeError(f"{error}\n{tb}" if tb else error)
                    return payload.schedule
            except TimeoutError as exc:
                raise OptimizerProcessUnavailable(
                    "Optimizer schedule call timed out after " f"{timeout_s:.1f}s"
                ) from exc
            finally:
                if not reply_read:
                    self.stop()


_optimizer_process: OptimizerProcess | None = None


def get_optimizer_process() -> OptimizerProcess:
    global _optimizer_process
    if _optimizer_process is None:
        _optimizer_process = OptimizerProcess(init_child_logger("OptimizerProcess"))
    return _optimizer_process


async def schedule_in_process(
    optimizer_type: str,
    graph: RuntimeGraph,
    workers: list[str],
    worker_profiles: Mapping[str, WorkerProfile],
    data_profile_results: Mapping[str, Sequence[DataProfileResultRow]] | None = None,
) -> Schedule:
    """Generate one schedule in the warm optimizer process for the current token."""
    return await get_optimizer_process().generate_schedule(
        optimizer_type=optimizer_type,
        runtime_graph=graph,
        worker_names=workers,
        worker_profiles=worker_profiles,
        data_profile_results=data_profile_results,
        bearer_token=runtime_token_var.get(),
    )


def stop_optimizer_process() -> None:
    global _optimizer_process
    if _optimizer_process is not None:
        _optimizer_process.stop()
        _optimizer_process = None
