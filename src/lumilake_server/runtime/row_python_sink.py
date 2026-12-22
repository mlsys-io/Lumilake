"""The row Python owner sink: one FlowMesh python child behind ``PythonStepSink``.

``RowPythonSink`` compiles the plan's program table, stages the program table
into one generated child source, starts one hardened FlowMesh ``python`` task
pinned to the placed CPU worker, waits for the child's one authenticated
connection on the host helper's socket, then drives the framed wire against
that single serial child.

Outstanding submitted steps, queued or in flight, are bounded by the plan's
shared outstanding-step budget. The child runs each invoke to completion and
answers with one ``member_start`` frame per member and one reply; the
worker-side watchdog is armed when the invoke is
sent against member one's budget, advances only on the next member's valid
frame, and its expiry fails the child closed. Each terminal result is recorded
in the result ledger before it is released to the caller; the controller owns
deadlines and fencing.

FlowMesh calls the sink needs go through :class:`RowPythonLifecycle`, so tests
supply a stand-in without a server or Docker.
"""

import asyncio
import socket
import struct
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Protocol, Self

from flowmesh import AsyncFlowMesh
from pydantic import JsonValue

from lumilake_server.data_specs import PYTHON_TASK_TYPE
from lumilake_server.runtime import python_step
from lumilake_server.runtime.flowmesh_client import flowmesh_for_context
from lumilake_server.runtime.row_python import (
    RowPythonPlacement,
    RowPythonRefusal,
)
from lumilake_server.runtime.row_python_helper import (
    HostIpcHelper,
    new_challenge,
)
from lumilake_server.runtime.row_python_programs import (
    RowPythonTable,
    child_source,
    compile_row_python_plans,
)
from lumilake_server.runtime.row_python_wire import (
    MAX_REPLY_BYTES,
    CloseFrame,
    InvokeFrame,
    MemberStartFrame,
    ReadyFrame,
    ReplyFrame,
    RowWireError,
    decode_body,
    encode_body,
    read_exact,
)
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.runtime.row_steps import (
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
)

DEFAULT_OUTER_TTL_S = 3600.0
"""Outer FlowMesh python task TTL, the FlowMesh python maximum."""
DEFAULT_READY_TIMEOUT_S = 300.0
"""How long the child has to connect and authenticate before start fails."""
DEFAULT_MEMBER_SLACK_S = 30.0
"""Worker-side allowance beyond a member's budget before the child is killed."""
MAX_RETAINED_RESULTS = 256
"""The most settled results kept in the ledger for duplicate settlement checks."""
_HEADER_BYTES = 4
_TERMINAL_TASK_STATUSES = frozenset({"FAILED", "CANCELLED", "DONE"})


class RowPythonError(RuntimeError):
    """The owner or child failed closed; the job must fail."""


class ChildConn(Protocol):
    """The socket operations the sink uses, satisfied by ``socket.socket``."""

    def sendall(self, data: bytes) -> None: ...

    def recv(self, size: int) -> bytes: ...

    def settimeout(self, timeout: float | None) -> None: ...

    def shutdown(self, how: int) -> None: ...

    def close(self) -> None: ...


class RowPythonGate(Protocol):
    """Opens the one-use child door: stage before start, accept once after."""

    def stage(self) -> str:
        """Prepare the IPC directory and socket before the task is submitted."""
        ...

    def accept(self, challenge: str, timeout_s: float) -> ChildConn:
        """Accept the child's one connection and check its challenge."""
        ...

    def close(self) -> None:
        """Remove the directory and listener on every exit path."""
        ...


class LocalHostGate:
    """A gate backed by :class:`HostIpcHelper` on this host."""

    def __init__(
        self,
        placement: RowPythonPlacement,
        expected_uid: int | None = None,
    ) -> None:
        self._placement = placement
        self._expected_uid = expected_uid
        self._helper: HostIpcHelper | None = None

    def stage(self) -> str:
        if self._expected_uid is None:
            helper = HostIpcHelper(
                self._placement.ipc_host_root, self._placement.ipc_container_root
            )
        else:
            helper = HostIpcHelper(
                self._placement.ipc_host_root,
                self._placement.ipc_container_root,
                expected_uid=self._expected_uid,
            )
        self._helper = helper
        try:
            helper.stage()
            helper.check_socket_permissions()
        except BaseException:
            self._helper = None
            helper.close()
            raise
        return helper.door().container_socket

    def accept(self, challenge: str, timeout_s: float) -> ChildConn:
        if self._helper is None:
            raise RowPythonError("gate was not staged")
        return self._helper.accept_one(challenge, timeout_s=timeout_s)

    def close(self) -> None:
        helper = self._helper
        self._helper = None
        if helper is not None:
            helper.close()


class RowPythonTaskHandle(Protocol):
    """Identifiers of the one started FlowMesh python child task."""

    @property
    def workflow_id(self) -> str: ...

    @property
    def task_id(self) -> str: ...


class RowPythonTaskState(Protocol):
    """The task facts the sink reads from a FlowMesh task."""

    @property
    def status(self) -> Any: ...


class RowPythonLifecycle(Protocol):
    """FlowMesh calls the sink needs; tests supply a stand-in."""

    async def start(self, workflow: dict[str, Any]) -> RowPythonTaskHandle:
        """Submit the one child task workflow and return its ids."""
        ...

    async def retrieve(self, task_id: str) -> RowPythonTaskState:
        """Read the task's current state."""
        ...

    async def stop(self, task_id: str) -> None:
        """Ask the worker to stop the child task."""
        ...


class _SdkHandle:
    def __init__(self, workflow_id: str, task_id: str) -> None:
        self._workflow_id = workflow_id
        self._task_id = task_id

    @property
    def workflow_id(self) -> str:
        return self._workflow_id

    @property
    def task_id(self) -> str:
        return self._task_id


class _SdkLifecycle:
    def __init__(self, fm: AsyncFlowMesh) -> None:
        self._fm = fm

    async def start(self, workflow: dict[str, Any]) -> RowPythonTaskHandle:
        response = await self._fm.workflows.submit(workflow)
        return _SdkHandle(response.workflow_id, response.tasks[0].task_id)

    async def retrieve(self, task_id: str) -> RowPythonTaskState:
        return await self._fm.tasks.retrieve(task_id)

    async def stop(self, task_id: str) -> None:
        await self._fm.tasks.stop(task_id)


class _EntryState(StrEnum):
    """Where one submitted step stands in the child's serial register."""

    QUEUED = "queued"
    IN_FLIGHT = "in_flight"
    SETTLED = "settled"


class _Entry:
    def __init__(
        self,
        key: StepKey,
        seq: int,
        program_id: str,
        slots: list[list[JsonValue]],
        seed: int | None = None,
    ) -> None:
        self.key = key
        self.seq = seq
        self.program_id = program_id
        self.slots = slots
        self.seed = seed
        self.state = _EntryState.QUEUED
        self.member = 0


class ResultLedger:
    """Records each settled step once before its result is released."""

    def __init__(self, limit: int = MAX_RETAINED_RESULTS) -> None:
        self._limit = limit
        self._results: OrderedDict[StepKey, StepResult] = OrderedDict()

    def record(self, result: StepResult) -> None:
        if result.key in self._results:
            raise RowPythonError(f"step {result.key} settled twice")
        self._results[result.key] = result
        if len(self._results) > self._limit:
            self._results.popitem(last=False)

    def get(self, key: StepKey) -> StepResult | None:
        return self._results.get(key)


class RowPythonSink:
    """``PythonStepSink`` over one dedicated FlowMesh python child."""

    def __init__(
        self,
        plan: RowRepeatPlan | Sequence[RowRepeatPlan],
        placement: RowPythonPlacement,
        invariant_values: Mapping[str, list[JsonValue]],
        lifecycle: RowPythonLifecycle,
        gate: RowPythonGate,
        *,
        ledger: ResultLedger | None = None,
        outer_ttl_s: float = DEFAULT_OUTER_TTL_S,
        ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
        member_slack_s: float = DEFAULT_MEMBER_SLACK_S,
        plan_invariants: Mapping[str, Mapping[str, list[JsonValue]]] | None = None,
    ) -> None:
        plans = [plan] if isinstance(plan, RowRepeatPlan) else list(plan)
        if not plans:
            raise RowPythonRefusal("a row Python child needs at least one plan")
        self._plans = plans
        self._plan_by_id = {item.plan_id: item for item in plans}
        self._plan = plans[0]
        self._placement = placement
        self._invariants_by_plan: dict[str, dict[str, list[JsonValue]]] = {}
        self._validate_invariants: set[str] = set()
        for item in plans:
            if plan_invariants is not None:
                if item.plan_id not in plan_invariants:
                    continue
                raw = plan_invariants[item.plan_id]
            elif len(plans) == 1:
                raw = invariant_values
            else:
                raw = {}
            self._invariants_by_plan[item.plan_id] = {
                name: list(values) for name, values in raw.items()
            }
            self._validate_invariants.add(item.plan_id)
        self._lifecycle = lifecycle
        self._gate = gate
        self._ledger = ResultLedger() if ledger is None else ledger
        self._outer_ttl_s = outer_ttl_s
        self._ready_timeout_s = ready_timeout_s
        self._member_slack_s = member_slack_s
        self._table: RowPythonTable = compile_row_python_plans(plans)
        for program in self._table.programs:
            owner_plan_id = self._table.plan_by_program.get(program.program_id)
            if owner_plan_id is None:
                raise RowPythonRefusal(
                    f"program {program.program_id} has no owning repeat plan"
                )
            if owner_plan_id not in self._validate_invariants:
                continue
            plan_invariants_for = self._invariants_by_plan.get(owner_plan_id, {})
            owner_plan = self._plan_by_id[owner_plan_id]
            for slot in program.slots:
                if slot.kind == "invariant" and slot.name not in plan_invariants_for:
                    raise RowPythonRefusal(
                        f"row repeat '{owner_plan.authored_id}': invariant"
                        f" {slot.name!r} has no staged values"
                    )
        self._programs = {p.program_id: p for p in self._table.programs}
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()
        self._entries: dict[int, _Entry] = {}
        self._by_key: dict[StepKey, int] = {}
        self._queue: list[_Entry] = []
        self._active: _Entry | None = None
        self._next_seq = 0
        self._submitted = 0
        self._settled = 0
        self._closed = False
        self._started = False
        self._handle: RowPythonTaskHandle | None = None
        self._conn: ChildConn | None = None
        self._pump_task: asyncio.Task[None] | None = None
        self._fault: BaseException | None = None
        self._watchdog_deadline: float | None = None

    @classmethod
    def for_flowmesh(
        cls,
        plan: RowRepeatPlan | Sequence[RowRepeatPlan],
        placement: RowPythonPlacement,
        invariant_values: Mapping[str, list[JsonValue]],
        fm: AsyncFlowMesh,
        gate: RowPythonGate | None = None,
        *,
        outer_ttl_s: float = DEFAULT_OUTER_TTL_S,
        ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
        plan_invariants: Mapping[str, Mapping[str, list[JsonValue]]] | None = None,
    ) -> Self:
        return cls(
            plan,
            placement,
            invariant_values,
            _SdkLifecycle(fm),
            LocalHostGate(placement) if gate is None else gate,
            outer_ttl_s=outer_ttl_s,
            ready_timeout_s=ready_timeout_s,
            plan_invariants=plan_invariants,
        )

    @property
    def table(self) -> RowPythonTable:
        return self._table

    @property
    def ledger(self) -> ResultLedger:
        return self._ledger

    @property
    def outstanding(self) -> int:
        return len(self._entries)

    @property
    def submitted(self) -> int:
        return self._submitted

    @property
    def settled(self) -> int:
        return self._settled

    @property
    def child_task_id(self) -> str | None:
        return None if self._handle is None else self._handle.task_id

    # -- the StepSink surface ------------------------------------------------

    def submit(self, step: PythonStep) -> None:
        if self._closed:
            raise RuntimeError("row python sink is closed")
        if self._fault is not None:
            raise RowPythonError(f"row python child failed: {self._fault}")
        if step.key in self._by_key:
            raise ValueError(f"python step {step.key} is already open")
        cap = self._plan.outstanding_cap
        if len(self._entries) >= cap:
            raise RowPythonRefusal(
                f"row repeat '{self._plan.authored_id}': outstanding python step"
                f" cap reached ({cap}); refusing the next submit"
            )
        program_id = self._table.by_entry_step.get(step.key.step_id)
        if program_id is None:
            raise RowPythonRefusal(
                f"python step '{step.key.step_id}' names no compiled row Python"
                " program"
            )
        program = self._programs[program_id]
        if len(step.inputs) != len(program.slots):
            raise RowPythonRefusal(
                f"python step {step.key} passes {len(step.inputs)} input lists;"
                f" program {program.program_id} declares {len(program.slots)} slots"
            )
        seq = self._next_seq
        self._next_seq += 1
        entry = _Entry(
            key=step.key,
            seq=seq,
            program_id=program.program_id,
            slots=[list(values) for values in step.inputs],
            seed=step.seed,
        )
        self._submitted += 1
        self._entries[seq] = entry
        self._by_key[step.key] = seq
        self._queue.append(entry)
        if self._pump_task is None or self._pump_task.done():
            self._pump_task = asyncio.get_running_loop().create_task(self._pump())

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        seq = self._by_key.get(key)
        if seq is None:
            return
        entry = self._entries.get(seq)
        if entry is None:
            return
        if entry.state is _EntryState.QUEUED:
            self._settle_entry(
                entry,
                StepOutcome.FAILED,
                [],
                "python step cancelled before dispatch",
            )
        # An in-flight step cannot be interrupted inside the child: it stays
        # outstanding until its reply settles it.

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        unsettled = self._submitted - self._settled
        if self._pump_task is not None and not self._pump_task.done():
            self._pump_task.cancel()
            try:
                await self._pump_task
            except asyncio.CancelledError:
                pass
        fault = self._fault
        exit_error: RowPythonError | None = None
        try:
            if fault is None and unsettled == 0 and self._conn is not None:
                try:
                    await self._send(CloseFrame())
                    await self._drain_child_exit()
                except RowPythonError as exc:
                    exit_error = exc
        finally:
            self._close_conn()
            self._gate.close()
            if self._handle is not None:
                try:
                    if unsettled:
                        await self._stop_child(self._handle.task_id)
                    else:
                        await self._verify_child_exit(self._handle.task_id)
                except RowPythonError as exc:
                    if fault is None and exit_error is None:
                        exit_error = exc
        if fault is not None:
            raise RowPythonError(f"row python child failed: {fault}") from fault
        if exit_error is not None:
            raise exit_error
        if unsettled:
            raise RuntimeError(f"close called with {unsettled} unsettled python steps")

    # -- the pump ------------------------------------------------------------

    async def _pump(self) -> None:
        try:
            if not self._started:
                await self._start_child()
            while True:
                if self._active is not None:
                    await self._read_reply(self._active)
                    continue
                entry = self._next_queued()
                if entry is None:
                    return
                await self._issue(entry)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fault = exc
            self._fail_outstanding(exc)

    def _next_queued(self) -> _Entry | None:
        while self._queue:
            entry = self._queue.pop(0)
            if (
                entry.state is _EntryState.QUEUED
                and self._entries.get(entry.seq) is entry
            ):
                return entry
        return None

    async def _start_child(self) -> None:
        self._started = True
        runtime = await python_step.publish_blob(python_step.runtime_blob())
        challenge = new_challenge()
        container_socket = await asyncio.to_thread(self._gate.stage)
        source = child_source(self._table, container_socket, challenge)
        workflow = child_workflow(
            self._plan,
            self._table,
            self._placement,
            source,
            runtime,
            outer_ttl_s=self._outer_ttl_s,
        )
        self._handle = await self._lifecycle.start(workflow)
        conn = await asyncio.to_thread(
            self._gate.accept, challenge, self._ready_timeout_s
        )
        self._conn = conn
        await self._send(ReadyFrame(plan_id=self._table.plan_id))

    async def _issue(self, entry: _Entry) -> None:
        entry.state = _EntryState.IN_FLIGHT
        entry.member = 0
        self._active = entry
        # The watchdog is armed on send, against member one's budget, so a
        # child that takes the invoke and never starts member one still expires.
        first = self._programs[entry.program_id].members[0]
        self._watchdog_deadline = (
            time.monotonic() + first.timeout_s + self._member_slack_s
        )
        budget_ms = max(1, int(self._outer_ttl_s * 1000))
        await self._send(
            InvokeFrame(
                seq=entry.seq,
                program_id=entry.program_id,
                slots=entry.slots,
                seed=entry.seed,
                remaining_ms=budget_ms,
            )
        )

    async def _read_reply(self, entry: _Entry) -> None:
        conn = self._conn
        if conn is None:
            raise RowPythonError("child connection is closed")
        while True:
            timeout = self._read_timeout()
            frame = await asyncio.to_thread(_read_one, conn, timeout)
            if frame is None:
                raise RowPythonError(
                    f"child closed while step {entry.key} was in flight"
                )
            if isinstance(frame, MemberStartFrame):
                self._accept_member_start(entry, frame)
                continue
            if isinstance(frame, ReplyFrame):
                self._accept_reply(entry, frame)
                return
            raise RowPythonError(f"unexpected child frame {type(frame).__name__}")

    def _read_timeout(self) -> float | None:
        if self._watchdog_deadline is None:
            return None
        remaining = self._watchdog_deadline - time.monotonic()
        if remaining <= 0:
            raise RowPythonError("worker watchdog expired")
        return remaining

    def _accept_member_start(self, entry: _Entry, frame: MemberStartFrame) -> None:
        if frame.seq != entry.seq:
            raise RowPythonError(
                f"member_start for seq {frame.seq}, expected {entry.seq}"
            )
        if frame.index != entry.member:
            raise RowPythonError(
                f"member_start index {frame.index}, expected {entry.member}"
            )
        program = self._programs[entry.program_id]
        if frame.step_id != program.members[frame.index].step_id:
            raise RowPythonError(
                f"member_start step {frame.step_id!r}, expected"
                f" {program.members[frame.index].step_id!r}"
            )
        timeout_s = program.members[frame.index].timeout_s
        self._watchdog_deadline = time.monotonic() + timeout_s + self._member_slack_s
        entry.member += 1

    def _accept_reply(self, entry: _Entry, frame: ReplyFrame) -> None:
        if frame.seq != entry.seq:
            raise RowPythonError(f"reply for seq {frame.seq}, expected {entry.seq}")
        self._settle_entry(entry, *self._outcome_of(entry, frame))
        self._active = None
        self._watchdog_deadline = None

    def _outcome_of(
        self, entry: _Entry, reply: ReplyFrame
    ) -> tuple[StepOutcome, list[JsonValue], str | None]:
        if reply.ok:
            value = reply.output
            if not isinstance(value, list):
                return StepOutcome.FAILED, [], "reply output is not a list"
            return StepOutcome.SUCCEEDED, value, None
        program = self._programs[entry.program_id]
        failed_member = reply.failed_member
        member_name = entry.program_id
        if failed_member is not None and 0 <= failed_member < len(program.members):
            member_name = program.members[failed_member].authored_id
        error = reply.error or "member failed"
        owner_plan_id = self._table.plan_by_program.get(entry.program_id)
        owner_plan = (
            self._plan_by_id.get(owner_plan_id) if owner_plan_id is not None else None
        )
        authored = (
            owner_plan.authored_id
            if owner_plan is not None
            else (self._plan.authored_id)
        )
        reason = (
            f"row repeat '{authored}' position"
            f" {entry.key.position} attempt {entry.key.attempt} iteration"
            f" {entry.key.iteration} member '{member_name}': {error}"
        )
        return StepOutcome.FAILED, [], reason

    def _settle_entry(
        self,
        entry: _Entry,
        outcome: StepOutcome,
        value: list[JsonValue],
        error: str | None,
    ) -> None:
        if self._entries.get(entry.seq) is not entry:
            return
        result = StepResult(
            key=entry.key,
            outcome=outcome,
            value=value,
            usage=None,
            error=error,
        )
        del self._entries[entry.seq]
        self._by_key.pop(entry.key, None)
        entry.state = _EntryState.SETTLED
        self._settled += 1
        self._ledger.record(result)
        self._results.put_nowait(result)

    def _fail_outstanding(self, exc: BaseException) -> None:
        reason = f"row python child failed: {type(exc).__name__}: {exc}"
        for entry in list(self._entries.values()):
            outcome = (
                StepOutcome.UNKNOWN
                if entry.state is _EntryState.IN_FLIGHT
                else StepOutcome.FAILED
            )
            self._settle_entry(entry, outcome, [], reason)
        self._queue.clear()
        self._active = None
        self._watchdog_deadline = None

    async def _send(self, frame: Any) -> None:
        conn = self._conn
        if conn is None:
            raise RowPythonError("child connection is closed")
        data = encode_body(frame)
        await asyncio.to_thread(conn.sendall, data)

    async def _drain_child_exit(self) -> None:
        conn = self._conn
        if conn is None:
            return
        deadline = time.monotonic() + 10.0
        remaining = deadline - time.monotonic()
        frame = await asyncio.to_thread(_read_one, conn, max(0.01, remaining))
        if frame is not None:
            raise RowPythonError(
                f"unexpected child frame {type(frame).__name__} after close"
            )

    def _close_conn(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

    async def _stop_child(self, task_id: str) -> None:
        """Stop the child task and wait until it is terminal."""
        info = await self._lifecycle.retrieve(task_id)
        if str(info.status) not in _TERMINAL_TASK_STATUSES:
            await self._lifecycle.stop(task_id)
        deadline = time.monotonic() + 60.0
        while str(info.status) not in _TERMINAL_TASK_STATUSES:
            if time.monotonic() >= deadline:
                raise RowPythonError(f"child task {task_id} did not stop")
            await asyncio.sleep(0.05)
            info = await self._lifecycle.retrieve(task_id)

    async def _verify_child_exit(
        self, task_id: str, natural_exit_s: float = 10.0
    ) -> None:
        """Require the child to exit normally, stopping it if it lingers."""
        info = await self._lifecycle.retrieve(task_id)
        natural_deadline = time.monotonic() + natural_exit_s
        while (
            str(info.status) not in _TERMINAL_TASK_STATUSES
            and time.monotonic() < natural_deadline
        ):
            await asyncio.sleep(0.05)
            info = await self._lifecycle.retrieve(task_id)
        if str(info.status) not in _TERMINAL_TASK_STATUSES:
            await self._lifecycle.stop(task_id)
            deadline = time.monotonic() + 60.0
            while str(info.status) not in _TERMINAL_TASK_STATUSES:
                if time.monotonic() >= deadline:
                    raise RowPythonError(f"child task {task_id} did not stop")
                await asyncio.sleep(0.05)
                info = await self._lifecycle.retrieve(task_id)
        status = str(info.status)
        if status != "DONE":
            raise RowPythonError(f"child task {task_id} ended with status {status}")


def _read_one(
    conn: ChildConn, timeout: float | None
) -> MemberStartFrame | ReplyFrame | None:
    """Read one child frame from the socket with the strict wire parser."""
    conn.settimeout(timeout)

    def _read(size: int) -> bytes:
        try:
            return conn.recv(size)
        except TimeoutError as exc:
            raise RowPythonError(
                "worker watchdog expired on the active member"
            ) from exc
        except OSError as exc:
            raise RowPythonError(f"child connection failed: {exc}") from exc

    header = read_exact(_read, _HEADER_BYTES)
    if header is None:
        return None
    (size,) = struct.unpack(">I", header)
    if size == 0 or size > MAX_REPLY_BYTES:
        raise RowWireError(f"frame of {size} bytes exceeds the {MAX_REPLY_BYTES} bound")
    body = read_exact(_read, size)
    if body is None:
        raise RowWireError("stream ended before a frame body")
    frame = decode_body(body)
    if isinstance(frame, (MemberStartFrame, ReplyFrame)):
        return frame
    raise RowWireError(f"unexpected child frame {type(frame).__name__}")


def child_workflow(
    plan: RowRepeatPlan | Sequence[RowRepeatPlan],
    table: RowPythonTable,
    placement: RowPythonPlacement,
    source: str,
    runtime: python_step.PublishedBlob,
    *,
    outer_ttl_s: float = DEFAULT_OUTER_TTL_S,
) -> dict[str, Any]:
    """The FlowMesh workflow for the one pinned row Python child task."""
    spec: dict[str, Any] = {
        "taskType": PYTHON_TASK_TYPE,
        "code": source,
        "entrypoint": "main",
        "timeoutSeconds": outer_ttl_s,
        "network": "none",
        "blobs": [python_step._blob_entry(runtime)],
    }
    if table.contract.image:
        spec["image"] = table.contract.image
    hardware: dict[str, Any] = {}
    if table.contract.memory_mb is not None:
        hardware["memory"] = f"{table.contract.memory_mb}Mi"
    if hardware:
        spec["resources"] = {"hardware": hardware}
    first_plan = plan if isinstance(plan, RowRepeatPlan) else plan[0]
    node_name = f"row-python-{first_plan.plan_id}"
    return {
        "apiVersion": "flowmesh/v1",
        "kind": "Workflow",
        "metadata": {
            "name": node_name,
            "annotations": {
                "schedule_hint": {
                    "node_execution_order": [node_name],
                    "selected_worker": {"selected": {node_name: placement.worker_id}},
                    "allow_worker_fallback": False,
                }
            },
        },
        "spec": {"stages": [{"name": node_name, "spec": spec}]},
    }


def make_row_python_sink(
    plan: RowRepeatPlan,
    placement: RowPythonPlacement,
    invariant_values: Mapping[str, list[JsonValue]],
    fm: AsyncFlowMesh,
) -> RowPythonSink:
    """Build a sink from an explicit FlowMesh client."""
    return RowPythonSink.for_flowmesh(plan, placement, invariant_values, fm)


def default_row_python_owner(
    plan: RowRepeatPlan,
    placement: RowPythonPlacement,
    invariant_values: Mapping[str, list[JsonValue]],
) -> RowPythonSink:
    """The registered factory: the request's FlowMesh client and local gate."""
    return RowPythonSink.for_flowmesh(
        plan, placement, invariant_values, flowmesh_for_context()
    )
