"""Compile the Python steps of a ``RowRepeatPlan`` into one program table.

The table is frozen before the sandbox starts: every program's ordered members,
code digests, ordered input slots, output contract and member deadlines are
bound into it. The controller issues each lambda step on its own, so every
lambda step is its own program, with one slot per step input. A plan whose
lambda steps cannot share one sandbox is refused with ``RowPythonRefusal``
naming the repeat and body step.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lumilake_server.data_specs import GpuRequest, KeySeed, PythonMode
from lumilake_server.parser.constructs import LambdaDoc
from lumilake_server.runtime import python_step
from lumilake_server.runtime.row_python import (
    MAX_ROW_PYTHON_PROGRAMS,
    RowPythonMember,
    RowPythonMemberInput,
    RowPythonMemberInputKind,
    RowPythonProgram,
    RowPythonRefusal,
)
from lumilake_server.runtime.row_repeat_plan import (
    RowRepeatPlan,
    RowStep,
    check_keyed_step,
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
        by_authored = {item.authored_id: item for item in plan.steps}
        try:
            check_keyed_step(plan, step, by_authored)
        except ValueError as exc:
            raise _refuse(plan, step, str(exc)) from exc
    lambda_runtime.validate_source(step.op.code, step.op.fn_name, seeded=seeded)


def _member(
    plan: RowRepeatPlan,
    step: RowStep,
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
        inputs=tuple(
            RowPythonMemberInput(kind=RowPythonMemberInputKind.SLOT, slot=index)
            for index in range(len(step.inputs))
        ),
        seeded=isinstance(step.op.seed, KeySeed),
    )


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
    programs: list[RowPythonProgram] = []
    by_entry: dict[str, str] = {}
    sources: dict[str, str] = {}
    for step_id in python_ids:
        step = steps[step_id]
        program_id = f"{plan.authored_id}:{step_id}"
        programs.append(
            RowPythonProgram(
                program_id=program_id,
                entry_step_id=step_id,
                exit_step_id=step_id,
                members=(_member(plan, step),),
                slots=step.inputs,
                outputs=(step_id,),
            )
        )
        by_entry[step_id] = program_id
        if isinstance(step.op, LambdaDoc):
            sources[step_id] = step.op.code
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


def _staged_programs(table: RowPythonTable) -> tuple[list[str], dict[str, Any]]:
    """The distinct member sources and the program table the child receives once.

    Members name their source by its index, so a source shared by several
    members is sent once.
    """
    source_ids: dict[str, int] = {}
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
                    "source_id": source_ids.setdefault(code, len(source_ids)),
                    "inputs": [
                        {"kind": item.kind.value, "slot": item.slot}
                        for item in member.inputs
                    ],
                }
            )
        programs[entry.program_id] = {"members": members}
    return list(source_ids), programs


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
