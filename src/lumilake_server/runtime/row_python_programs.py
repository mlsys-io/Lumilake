"""Compile the Python steps of a ``RowRepeatPlan`` into one program table.

The table is frozen before the sandbox starts: every program's ordered members,
code digests, ordered input slots, output contract and member deadlines are
bound into it. A maximal local chain of lambda steps that only feed each other
becomes one program with one entry and one exit; every other lambda step is a
singleton program. A plan whose lambda steps cannot share one sandbox is
refused with ``RowPythonRefusal`` naming the repeat and body step.
"""

import hashlib
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lumilake_server.data_specs import GpuRequest, PythonMode
from lumilake_server.parser.constructs import LambdaDoc
from lumilake_server.runtime.row_python import (
    MAX_ROW_PYTHON_MEMBERS,
    MAX_ROW_PYTHON_PROGRAMS,
    RowPythonMember,
    RowPythonProgram,
    RowPythonProgramKind,
    RowPythonRefusal,
)
from lumilake_server.runtime.row_repeat_plan import (
    CARRY_PORT,
    RowRepeatPlan,
    RowStep,
)
from lumilake_server.utils import lambda_runtime

DEFAULT_MEMBER_TIMEOUT_S = 600.0
"""The deadline of a lambda member that names no ``timeout_s``."""


class RowPythonContract(BaseModel):
    """The sandbox facts every Python member of a repeat must share."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image: str | None = None
    memory_mb: int | None = None
    gpu: GpuRequest | None = None
    environment: dict[str, Any] = Field(default_factory=dict)
    mounts: tuple[str, ...] = ()


@dataclass(frozen=True)
class RowPythonTable:
    """The compiled Python programs of one repeat plan."""

    plan_id: str
    programs: tuple[RowPythonProgram, ...]
    contract: RowPythonContract
    by_entry_step: dict[str, str]

    def program_for(self, step_id: str) -> RowPythonProgram:
        """The program entered by ``step_id``."""
        program_id = self.by_entry_step.get(step_id)
        if program_id is None:
            raise KeyError(f"no compiled row Python program for step {step_id!r}")
        return next(p for p in self.programs if p.program_id == program_id)


def code_digest(code: str) -> str:
    """The SHA-256 of one spliced lambda source."""
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _refuse(plan: RowRepeatPlan, step: RowStep, reason: str) -> RowPythonRefusal:
    return RowPythonRefusal(
        f"row repeat '{plan.authored_id}' step '{step.authored_id}': {reason}"
    )


def _member_kind(plan: RowRepeatPlan, step: RowStep) -> RowPythonProgramKind:
    mode = step.op.mode if isinstance(step.op, LambdaDoc) else PythonMode.ROW
    if mode is PythonMode.ROW:
        return RowPythonProgramKind.ROW
    if mode is PythonMode.LIST:
        return RowPythonProgramKind.LIST
    raise _refuse(
        plan,
        step,
        f"mode {mode.value!r} is not admitted in a row repeat; use row or list",
    )


def _contract_of(step: RowStep) -> RowPythonContract:
    requirement = step.requirement
    return RowPythonContract(
        image=requirement.image,
        memory_mb=requirement.memory_mb,
        gpu=requirement.gpu,
    )


def _admit_step(plan: RowRepeatPlan, step: RowStep) -> None:
    if not isinstance(step.op, LambdaDoc):
        return
    if step.condition is not None:
        raise _refuse(plan, step, "a condition is not yet admitted in the row sandbox")
    if step.op.image is not None:
        raise _refuse(plan, step, "an image override cannot share the row sandbox")
    if step.op.gpu is not None:
        raise _refuse(plan, step, "a GPU request cannot run in the row sandbox")
    if step.op.seed is not None:
        raise _refuse(plan, step, "a keyed seed is not yet bound in the row sandbox")
    lambda_runtime.validate_source(step.op.code, step.op.fn_name)


def _member(plan: RowRepeatPlan, step: RowStep) -> RowPythonMember:
    if not isinstance(step.op, LambdaDoc):
        raise _refuse(plan, step, "only Lambda steps compile into the row sandbox")
    timeout = (
        DEFAULT_MEMBER_TIMEOUT_S if step.op.timeout_s is None else step.op.timeout_s
    )
    return RowPythonMember(
        step_id=step.step_id,
        authored_id=step.authored_id,
        fn_name=step.op.fn_name,
        kind=_member_kind(plan, step),
        code_sha256=code_digest(step.op.code),
        timeout_s=float(timeout),
    )


def _private_port_inputs(step: RowStep) -> list[str]:
    """The private step ids ``step`` reads through its port slots."""
    return [
        slot.name
        for slot in step.inputs
        if slot.kind == "port" and slot.name != CARRY_PORT
    ]


def _chain_successor(
    step: RowStep,
    steps: dict[str, RowStep],
    consumers: dict[str, list[str]],
    plan: RowRepeatPlan,
) -> str | None:
    """The step that continues ``step``'s chain, or ``None`` when it ends one."""
    branch_steps = {
        branch.step_id for route in plan.routes for branch in route.branches
    }
    if step.step_id in branch_steps:
        return None
    if plan.output.port == step.step_id:
        return None
    if any(route.source_port == step.step_id for route in plan.routes):
        return None
    used = consumers.get(step.step_id, [])
    if len(used) != 1:
        return None
    successor = steps.get(used[0])
    if successor is None or not isinstance(successor.op, LambdaDoc):
        return None
    if successor.condition is not None:
        return None
    if successor.step_id in branch_steps:
        return None
    ports = _private_port_inputs(successor)
    if len(ports) != 1 or ports[0] != step.step_id:
        return None
    if not isinstance(step.op, LambdaDoc):
        return None
    if _member_kind(plan, successor) is not _member_kind(plan, step):
        return None
    if step.op.mode is not successor.op.mode:
        return None
    return successor.step_id


def _merge_slots(
    members: list[RowStep],
) -> tuple[tuple[str, str], ...]:
    """One ordered slot list for a chain: every member's slots, deduplicated.

    The carry slot stays ``carry``; a member that reads the previous member's
    output is not a separate invocation slot, so only invariant slots and the
    chain entry's own private inputs remain. A lambda member always produces
    one value for its single consumer, so the chain passes it internally.
    """
    slots: list[tuple[str, str]] = []
    for index, step in enumerate(members):
        for slot in step.inputs:
            if (
                index > 0
                and slot.kind == "port"
                and slot.name == members[index - 1].step_id
            ):
                continue
            if slot.kind == "port" and slot.name == CARRY_PORT:
                item = ("carry", CARRY_PORT)
            else:
                item = (slot.kind, slot.name)
            if item not in slots:
                slots.append(item)
    return tuple(slots)


def compile_row_python(plan: RowRepeatPlan) -> RowPythonTable:
    """Compile every Python step of ``plan`` into its program table."""
    steps = {step.step_id: step for step in plan.steps}
    python_ids = [step.step_id for step in plan.steps if isinstance(step.op, LambdaDoc)]
    contract = None
    for step_id in python_ids:
        step = steps[step_id]
        _admit_step(plan, step)
        own = _contract_of(step)
        if contract is None:
            contract = own
        elif own != contract:
            raise _refuse(
                plan, step, "resource, image or mount set differs from the sandbox"
            )
    if contract is None:
        contract = RowPythonContract()
    consumers: dict[str, list[str]] = {step_id: [] for step_id in steps}
    for step in plan.steps:
        for dep in step.dependencies:
            consumers.setdefault(dep, []).append(step.step_id)
    chained_into = {
        succ
        for step_id in python_ids
        if (succ := _chain_successor(steps[step_id], steps, consumers, plan))
        is not None
    }
    programs: list[RowPythonProgram] = []
    by_entry: dict[str, str] = {}
    for step_id in python_ids:
        if step_id in chained_into:
            continue
        members: list[RowStep] = [steps[step_id]]
        current = step_id
        while True:
            successor = _chain_successor(steps[current], steps, consumers, plan)
            if successor is None:
                break
            members.append(steps[successor])
            current = successor
        if len(members) > MAX_ROW_PYTHON_MEMBERS:
            raise RowPythonRefusal(
                f"row repeat '{plan.authored_id}' chain of step"
                f" '{steps[step_id].authored_id}'"
                f" has {len(members)} members, above"
                f" {MAX_ROW_PYTHON_MEMBERS}"
            )
        program_id = f"{plan.authored_id}:{step_id}"
        programs.append(
            RowPythonProgram(
                program_id=program_id,
                entry_step_id=step_id,
                exit_step_id=members[-1].step_id,
                members=tuple(_member(plan, member) for member in members),
                slots=_merge_slots(members),
                outputs=(members[-1].step_id,),
            )
        )
        by_entry[step_id] = program_id
    if len(programs) > MAX_ROW_PYTHON_PROGRAMS:
        raise RowPythonRefusal(
            f"row repeat '{plan.authored_id}' has {len(programs)} Python programs,"
            f" above the {MAX_ROW_PYTHON_PROGRAMS} program limit"
        )
    return RowPythonTable(
        plan_id=plan.plan_id,
        programs=tuple(programs),
        contract=contract,
        by_entry_step=by_entry,
    )
