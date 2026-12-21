"""Compile the Python steps of a ``RowRepeatPlan`` into one program table.

The table is frozen before the sandbox starts: every program's ordered members,
code digests, ordered input slots, output contract and member deadlines are
bound into it. A maximal local chain of lambda steps that only feed each other
becomes one program with one entry and one exit; every other lambda step is a
singleton program. A plan whose lambda steps cannot share one sandbox is
refused with ``RowPythonRefusal`` naming the repeat and body step.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lumilake_server.data_specs import GpuRequest, KeySeed, Pairing, PythonMode
from lumilake_server.parser import keyed_seed
from lumilake_server.parser.constructs import LambdaDoc
from lumilake_server.runtime import python_step
from lumilake_server.runtime.row_python import (
    MAX_ROW_PYTHON_MEMBERS,
    MAX_ROW_PYTHON_PROGRAMS,
    RowPythonMember,
    RowPythonMemberInput,
    RowPythonMemberInputKind,
    RowPythonProgram,
    RowPythonRefusal,
)
from lumilake_server.runtime.row_repeat_plan import (
    CARRY_PORT,
    RowInputSlot,
    RowRepeatPlan,
    RowStep,
)
from lumilake_server.runtime.scripts.render import program, render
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
    """The compiled Python programs of one repeat plan, or several sharing one child.

    ``programs`` hold the code digests; ``sources`` maps each member step id
    of the repeat to its spliced lambda source, sent once in the staged table.
    ``plan_by_program`` maps each program id to the plan that owns it, and
    ``plan_ids`` lists every plan that shares the child in order.
    """

    plan_id: str
    programs: tuple[RowPythonProgram, ...]
    contract: RowPythonContract
    by_entry_step: dict[str, str]
    sources: dict[str, str]
    plan_by_program: dict[str, str] = field(default_factory=dict)
    plan_ids: tuple[str, ...] = ()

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


def _member_kind(plan: RowRepeatPlan, step: RowStep) -> PythonMode:
    mode = step.op.mode if isinstance(step.op, LambdaDoc) else PythonMode.ROW
    if mode in (PythonMode.ROW, PythonMode.LIST):
        return mode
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
    kind = _member_kind(plan, step)
    seeded = isinstance(step.op.seed, KeySeed)
    if kind is PythonMode.ROW and len(step.inputs) != 1:
        raise _refuse(
            plan,
            step,
            f"a row-mode step takes exactly one input list, got {len(step.inputs)}",
        )
    if step.op.seed is not None and not seeded:
        raise _refuse(plan, step, "a LambdaOp seed must be a key form")
    if seeded:
        _admit_seeded(plan, step, kind)
    lambda_runtime.validate_source(step.op.code, step.op.fn_name, seeded=seeded)


def _admit_seeded(plan: RowRepeatPlan, step: RowStep, kind: PythonMode) -> None:
    """Refuse a keyed seed outside the validated single-slot row form."""
    op = step.op
    if not isinstance(op, LambdaDoc):
        raise _refuse(plan, step, "a keyed seed needs a LambdaOp key form")
    spec = op.seed
    if not isinstance(spec, KeySeed):
        raise _refuse(plan, step, "a keyed seed needs a LambdaOp key form")
    if kind is not PythonMode.ROW:
        raise _refuse(plan, step, "a keyed seed needs a row-mode LambdaOp")
    if len(step.inputs) != 1 or step.inputs[0].kind != "port":
        raise _refuse(plan, step, "a seeded row-mode step takes exactly one slot")
    if len(op.inputs) != 1 or spec.key.node != op.inputs[0]:
        raise _refuse(plan, step, "a keyed seed must read the step's sole row source")
    if spec.pairing is not Pairing.UNIQUE:
        raise _refuse(plan, step, "a keyed seed in a row body must pair uniquely")
    try:
        parts = keyed_seed.key_parts(spec.key.path)
    except ValueError as exc:
        raise _refuse(plan, step, str(exc)) from exc
    if parts != [plan.key]:
        raise _refuse(plan, step, f"a keyed seed must read the repeat key '{plan.key}'")


def _member(
    plan: RowRepeatPlan,
    step: RowStep,
    previous_step_id: str | None,
    slots: tuple[RowInputSlot, ...],
) -> RowPythonMember:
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
        inputs=_member_inputs(step, previous_step_id, slots),
        seeded=isinstance(step.op.seed, KeySeed),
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
    if isinstance(step.op.seed, KeySeed) or isinstance(successor.op.seed, KeySeed):
        return None
    return successor.step_id


def _merge_slots(
    members: list[RowStep],
) -> tuple[RowInputSlot, ...]:
    """One ordered slot list for a chain: every member's slots, deduplicated.

    The carry slot stays ``carry``; a member that reads the previous member's
    output is not a separate invocation slot, so only invariant slots and the
    chain entry's own private inputs remain. A lambda member always produces
    one value for its single consumer, so the chain passes it internally.
    """
    slots: list[RowInputSlot] = []
    seen: set[tuple[str, str]] = set()
    for index, step in enumerate(members):
        for slot in step.inputs:
            previous = members[index - 1].step_id if index > 0 else ""
            if slot.kind == "port" and slot.name == previous:
                continue
            if slot.kind == "port" and slot.name == CARRY_PORT:
                item = RowInputSlot(kind="port", name=CARRY_PORT)
            else:
                item = slot
            key = (item.kind, item.name)
            if key not in seen:
                seen.add(key)
                slots.append(item)
    return tuple(slots)


def _member_inputs(
    member: RowStep,
    previous_step_id: str | None,
    slots: tuple[RowInputSlot, ...],
) -> tuple[RowPythonMemberInput, ...]:
    """Each member input as a program slot index or the previous member's output."""
    index_of: dict[tuple[str, str], int] = {
        (slot.kind, slot.name): i for i, slot in enumerate(slots)
    }
    out: list[RowPythonMemberInput] = []
    for slot in member.inputs:
        if (
            previous_step_id is not None
            and slot.kind == "port"
            and slot.name == previous_step_id
        ):
            out.append(RowPythonMemberInput(kind=RowPythonMemberInputKind.PREV))
            continue
        lookup: tuple[str, str] = (
            ("port", CARRY_PORT)
            if slot.kind == "port" and slot.name == CARRY_PORT
            else (slot.kind, slot.name)
        )
        index = index_of.get(lookup)
        if index is None:
            raise ValueError(
                f"member {member.authored_id} input {slot.name} has no program slot"
            )
        out.append(RowPythonMemberInput(kind=RowPythonMemberInputKind.SLOT, slot=index))
    return tuple(out)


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
    sources: dict[str, str] = {}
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
            head = steps[step_id].authored_id
            raise RowPythonRefusal(
                f"row repeat '{plan.authored_id}' chain of step"
                f" '{head}' has {len(members)} members, above"
                f" {MAX_ROW_PYTHON_MEMBERS}"
            )
        program_id = f"{plan.authored_id}:{step_id}"
        slots = _merge_slots(members)
        compiled_members: list[RowPythonMember] = []
        for index, member in enumerate(members):
            compiled = _member(
                plan,
                member,
                members[index - 1].step_id if index > 0 else None,
                slots,
            )
            compiled_members.append(compiled)
            if isinstance(member.op, LambdaDoc):
                if sources.get(member.step_id, member.op.code) != member.op.code:
                    raise _refuse(plan, member, "two lambdas share one step id")
                sources[member.step_id] = member.op.code
        programs.append(
            RowPythonProgram(
                program_id=program_id,
                entry_step_id=step_id,
                exit_step_id=members[-1].step_id,
                members=tuple(compiled_members),
                slots=slots,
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
        sources=sources,
        plan_by_program={item.program_id: plan.plan_id for item in programs},
        plan_ids=(plan.plan_id,),
    )


def compile_row_python_plans(plans: Sequence[RowRepeatPlan]) -> RowPythonTable:
    """Compile several plans into one program table for one shared child.

    Every plan must admit the same sandbox contract; a differing image,
    memory, GPU, environment or mount set is refused. Entry step ids and
    program ids must not collide across plans.
    """
    if not plans:
        raise RowPythonRefusal("a row Python child needs at least one plan")
    tables = [compile_row_python(plan) for plan in plans]
    contract = tables[0].contract
    for plan, table in zip(plans[1:], tables[1:]):
        if table.contract != contract:
            first = next(iter(plans[0].steps))
            raise RowPythonRefusal(
                f"row repeat '{plan.authored_id}' step '{first.authored_id}':"
                " resource, image or mount set differs from the shared row"
                " Python child"
            )
    programs: list[RowPythonProgram] = []
    by_entry: dict[str, str] = {}
    sources: dict[str, str] = {}
    plan_by_program: dict[str, str] = {}
    seen_programs: set[str] = set()
    for plan, table in zip(plans, tables):
        for entry in table.programs:
            if entry.program_id in seen_programs:
                raise RowPythonRefusal(
                    f"row repeat '{plan.authored_id}': program"
                    f" {entry.program_id!r} is duplicated in the shared child"
                )
            seen_programs.add(entry.program_id)
            programs.append(entry)
            plan_by_program[entry.program_id] = plan.plan_id
        for entry_step, program_id in table.by_entry_step.items():
            if entry_step in by_entry:
                raise RowPythonRefusal(
                    f"row repeat '{plan.authored_id}': step id {entry_step!r} is"
                    " duplicated in the shared child"
                )
            by_entry[entry_step] = program_id
        for step_id, code in table.sources.items():
            if step_id in sources and sources[step_id] != code:
                raise RowPythonRefusal(
                    f"row repeat '{plan.authored_id}': two lambdas share one step"
                    f" id {step_id!r}"
                )
            sources[step_id] = code
    return RowPythonTable(
        plan_id=tables[0].plan_id,
        programs=tuple(programs),
        contract=contract,
        by_entry_step=by_entry,
        sources=sources,
        plan_by_program=plan_by_program,
        plan_ids=tuple(plan.plan_id for plan in plans),
    )


def _staged_programs(table: RowPythonTable) -> dict[str, Any]:
    """The program table the child receives once, with its member sources."""
    programs: dict[str, Any] = {}
    for entry in table.programs:
        members: list[dict[str, Any]] = []
        for member in entry.members:
            code = table.sources.get(member.step_id)
            if code is None or code_digest(code) != member.code_sha256:
                raise RowPythonRefusal(
                    f"program {entry.program_id} member {member.step_id} source is"
                    " missing or changed after compiling"
                )
            members.append(
                {
                    "step_id": member.step_id,
                    "fn_name": member.fn_name,
                    "kind": member.kind.value,
                    "timeout_s": member.timeout_s,
                    "seeded": member.seeded,
                    "code": code,
                    "inputs": [
                        {"kind": item.kind.value, "slot": item.slot}
                        for item in member.inputs
                    ],
                }
            )
        programs[entry.program_id] = {"members": members}
    return programs


def child_source(table: RowPythonTable, socket_path: str, challenge: str) -> str:
    """The generated child task source: the plan's table and one-use challenge."""
    return render(
        program("row_python_child"),
        {
            "__SOCKET_PATH__": socket_path,
            "__CHALLENGE__": challenge,
            "__PROGRAMS__": json.dumps(
                _staged_programs(table),
                allow_nan=False,
                separators=(",", ":"),
            ),
            "__MODULE__": python_step.TASK_RUNTIME_MODULE,
            "__MOUNT__": python_step.TASK_RUNTIME_MOUNT,
        },
    )
