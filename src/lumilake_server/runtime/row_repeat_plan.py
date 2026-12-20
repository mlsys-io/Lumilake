"""The frozen ``RowRepeatPlan``: one keyed ``RepeatOp`` body, planned once.

A keyed ``RepeatOp`` keeps its body as one typed local DAG. The plan holds the
repeat's internal id, its authored id, the bound input list and gather ids, its
invariant bindings, key, stop flag, iteration bound and attempt deadlines, the
typed steps with their ordered input slots, the explicit closing branches of
each body router, the carry port and the output, and the resource requirement
of every step. Private step ids derive deterministically from the repeat id and
the authored body id, so one document always plans the same ids.

The parser builds the plan and threads it through the compiled job; the
runtime controller executes it. Serialization keeps the plan unchanged.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lumilake_server.data_specs import GpuRequest, PythonMode
from lumilake_server.ops.router_ops import ERROR_BRANCH, branch_lambda_code
from lumilake_server.parser.common import make_id
from lumilake_server.parser.constructs import (
    ChatDoc,
    ClassificationDoc,
    CompletionDoc,
    DocumentOp,
    EmbeddingDoc,
    FormatDoc,
    HttpFetchDoc,
    ImageGenDoc,
    LambdaDoc,
    RepeatOp,
    RouterOp,
    VisionDoc,
)

CARRY_PORT = "carry"
"""The port name of the private carry row the body reads through ``$in``."""
ROW_STEP_PREFIX = "rowstep"
"""The deterministic private step-id prefix inside a repeat."""
ROW_BRANCH_SEPARATOR = "."

type BodyStep = (
    LambdaDoc
    | ChatDoc
    | CompletionDoc
    | VisionDoc
    | ClassificationDoc
    | EmbeddingDoc
    | ImageGenDoc
    | FormatDoc
    | HttpFetchDoc
)
"""One typed executable body op; a router is expanded into branch steps."""

type PlanBodyOp = BodyStep | RouterOp


class RowPort(BaseModel):
    """A typed row port: the carry input, or one private step's output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    port: str
    """``CARRY_PORT`` for the carry input, else a private step id."""
    path: str = ""
    """A dotted path into the port value; empty for the whole value."""


class RowInvariantBinding(BaseModel):
    """A read-only whole invariant list a body step reads from the outer graph."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    """The authored outer id the body writes."""
    node: str
    """The outer runtime node id the invariant list binds to."""
    path: str = ""


class RowInputSlot(BaseModel):
    """One ordered input slot of a step: an invariant list or a private port."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["invariant", "port"]
    name: str
    """The invariant name, ``CARRY_PORT``, or a private step id."""
    path: str = ""


class RowRouteBranch(BaseModel):
    """One closing branch of a body router: its generated lambda step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    branch: str
    step_id: str
    closure: tuple[str, ...] = ()
    """Private step ids that read this branch, in body order."""


class RowRouteClosure(BaseModel):
    """One body router and its explicit closing branches, in routing order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    authored_id: str
    source_port: str
    """The port the router partitions: a private step id or ``CARRY_PORT``."""
    branches: tuple[RowRouteBranch, ...]
    error_branch: bool = False


class RowResourceRequirement(BaseModel):
    """The existing resource facts of one typed step that placement reads."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_type: str = "python"
    backend: str = "python"
    model: str | None = None
    mode: str | None = None
    """The Lambda mode (``list``, ``row``, ...), or None for a non-Lambda step."""
    config: dict[str, Any] = Field(default_factory=dict)
    """The step's fixed generation settings (model, sampling, limits, seed policy)."""
    gpu: GpuRequest | None = None
    gpu_memory_utilization: float | None = None
    memory_mb: int | None = None
    timeout_s: float | None = None
    image: str | None = None


class RowStep(BaseModel):
    """One typed step of the local DAG: its private id, op, slots and needs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str
    authored_id: str
    op: BodyStep
    inputs: tuple[RowInputSlot, ...] = ()
    requirement: RowResourceRequirement
    dependencies: tuple[str, ...] = ()
    """Private step ids this step reads through its port slots."""
    condition: dict[str, str] | None = None
    """A body condition, its node rewritten to the private step id."""
    clears_markers: bool = False
    """Mirrors ``LambdaDoc.clears_markers`` (excluded from its own dump)."""

    @model_validator(mode="after")
    def _restore_clears_markers(self) -> Self:
        if (
            isinstance(self.op, LambdaDoc)
            and self.op.clears_markers != self.clears_markers
        ):
            return self.model_copy(
                update={
                    "op": self.op.model_copy(
                        update={"clears_markers": self.clears_markers}
                    )
                }
            )
        return self


class RowRepeatPlan(BaseModel):
    """One keyed ``RepeatOp`` planned once: its local DAG and its gather."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_id: str
    """The repeat's internal op id, the key of the plan."""
    authored_id: str
    input_id: str
    """The bound whole input list the repeat reads at its gather boundary."""
    gather_id: str
    """The id the repeat's gathered output publishes under."""
    invariants: tuple[RowInvariantBinding, ...] = ()
    key: str
    until: str
    max_iter: int
    attempt_seconds: tuple[float, float]
    steps: tuple[RowStep, ...]
    routes: tuple[RowRouteClosure, ...] = ()
    carry_port: RowPort = RowPort(port=CARRY_PORT)
    output: RowPort
    active_attempts: int = 64
    outstanding_cap: int = 128

    @model_validator(mode="after")
    def _check(self) -> Self:
        step_ids = [step.step_id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError(f"row repeat '{self.authored_id}' has duplicate step ids")
        known = set(step_ids)
        invariant_names = {item.name for item in self.invariants}
        seen: set[str] = set()
        for step in self.steps:
            for dep in step.dependencies:
                if dep not in known:
                    raise ValueError(
                        f"row repeat '{self.authored_id}' step '{step.authored_id}'"
                        f" depends on unknown step '{dep}'"
                    )
                if dep not in seen:
                    raise ValueError(
                        f"row repeat '{self.authored_id}' step '{step.authored_id}'"
                        f" reads '{dep}' before it is ordered"
                    )
            if len(step.inputs) != len(step.op.inputs):
                raise ValueError(
                    f"row repeat '{self.authored_id}' step '{step.authored_id}' has"
                    f" {len(step.inputs)} slots for {len(step.op.inputs)} inputs"
                )
            for slot in step.inputs:
                if slot.kind == "invariant" and slot.name not in invariant_names:
                    raise ValueError(
                        f"row repeat '{self.authored_id}' step '{step.authored_id}'"
                        f" reads unknown invariant '{slot.name}'"
                    )
                if slot.kind == "port":
                    if slot.name != CARRY_PORT and slot.name not in known:
                        raise ValueError(
                            f"row repeat '{self.authored_id}' step '{step.authored_id}'"
                            f" reads unknown port '{slot.name}'"
                        )
                    if slot.name != CARRY_PORT and slot.name not in seen:
                        raise ValueError(
                            f"row repeat '{self.authored_id}' step '{step.authored_id}'"
                            f" reads port '{slot.name}' before it is ordered"
                        )
            seen.add(step.step_id)
        if self.output.port != CARRY_PORT and self.output.port not in known:
            raise ValueError(
                f"row repeat '{self.authored_id}' output port '{self.output.port}'"
                " is unknown"
            )
        for route in self.routes:
            if route.source_port != CARRY_PORT and route.source_port not in known:
                raise ValueError(
                    f"row repeat '{self.authored_id}' router '{route.authored_id}'"
                    f" reads unknown port '{route.source_port}'"
                )
            for branch in route.branches:
                if branch.step_id not in known:
                    raise ValueError(
                        f"row repeat '{self.authored_id}' router '{route.authored_id}'"
                        f" branch '{branch.branch}' step '{branch.step_id}' unknown"
                    )
                for user in branch.closure:
                    if user not in known:
                        raise ValueError(
                            f"row repeat '{self.authored_id}' router"
                            f" '{route.authored_id}' closure step '{user}' unknown"
                        )
        return self


def row_step_id(repeat_id: str, authored_id: str) -> str:
    """The deterministic private step id of one body op inside ``repeat_id``."""
    return make_id(repeat_id, ROW_STEP_PREFIX, authored_id)


def row_branch_step_id(repeat_id: str, router_id: str, branch: str) -> str:
    """The deterministic private step id of one router branch inside ``repeat_id``."""
    return row_step_id(repeat_id, f"{router_id}{ROW_BRANCH_SEPARATOR}{branch}")


def body_step_ids(repeat_id: str, body: tuple[DocumentOp, ...]) -> dict[str, str]:
    """Map every authored body id (and ``<router>.<branch>``) to its private id."""
    ids: dict[str, str] = {}
    for entry in body:
        if isinstance(entry, RouterOp):
            for branch in entry.branches:
                ids[f"{entry.id}.{branch}"] = row_branch_step_id(
                    repeat_id, entry.id, branch
                )
        elif isinstance(entry, RepeatOp):
            continue
        else:
            ids[entry.id] = row_step_id(repeat_id, entry.id)
    return ids


def _body_step(repeat_id: str, entry: DocumentOp) -> BodyStep | None:
    """``entry`` as a typed executable body step, or None for any other op."""
    if isinstance(entry, LambdaDoc):
        return entry
    if isinstance(entry, ChatDoc):
        return entry
    if isinstance(entry, CompletionDoc):
        return entry
    if isinstance(entry, VisionDoc):
        return entry
    if isinstance(entry, ClassificationDoc):
        return entry
    if isinstance(entry, EmbeddingDoc):
        return entry
    if isinstance(entry, ImageGenDoc):
        return entry
    if isinstance(entry, FormatDoc):
        return entry
    if isinstance(entry, HttpFetchDoc):
        return entry
    return None


def requirement_for(entry: BodyStep) -> RowResourceRequirement:
    """The existing resource facts of one typed body op as a typed requirement."""
    if isinstance(entry, LambdaDoc):
        return RowResourceRequirement(
            task_type="python",
            backend="python",
            mode=entry.mode.value,
            memory_mb=entry.memory_mb,
            timeout_s=entry.timeout_s,
            image=entry.image,
            gpu=entry.gpu,
        )
    config = getattr(entry, "config", None)
    if not isinstance(config, BaseModel):
        return RowResourceRequirement(task_type="api", backend="api")
    model = getattr(config, "model", None)
    api = getattr(config, "api", None)
    external = api is not None
    utilization = getattr(config, "gpu_memory_utilization", None)
    return RowResourceRequirement(
        task_type="api" if external else "inference",
        backend="api" if external else "vllm",
        model=model if isinstance(model, str) else None,
        config=config.model_dump(mode="json", exclude_none=True),
        gpu_memory_utilization=(
            utilization if isinstance(utilization, float) and not external else None
        ),
    )


def plan_from_repeat(
    repeat: RepeatOp,
    plan_id: str,
    input_id: str,
    gather_id: str,
    invariant_nodes: dict[str, str],
) -> RowRepeatPlan:
    """Build the deterministic plan skeleton of one keyed repeat."""
    if not repeat.keyed:
        raise ValueError(f"RepeatOp '{repeat.id}' is not a keyed row repeat")
    limit = repeat.max_iter
    if limit is None:
        raise ValueError(f"RepeatOp '{repeat.id}' lacks max_iter")
    key = repeat.key
    until = repeat.until
    if key is None or until is None:
        raise ValueError(f"RepeatOp '{repeat.id}' lacks key or until")
    seconds = repeat.attempt_seconds
    if seconds is None or len(seconds) != 2:
        raise ValueError(f"RepeatOp '{repeat.id}' lacks attempt_seconds")
    body = tuple(repeat.body)
    ids = body_step_ids(plan_id, body)
    steps: list[RowStep] = []
    routes: list[RowRouteClosure] = []
    for entry in body:
        if isinstance(entry, RouterOp):
            source = entry.inputs[0] if entry.inputs else "$in"
            source_port = CARRY_PORT if source == "$in" else ids.get(source, "")
            if not source_port:
                raise ValueError(
                    f"RepeatOp '{repeat.id}' router '{entry.id}' reads unknown"
                    f" body op '{source}'"
                )
            source_slot = RowInputSlot(
                kind="port" if source == "$in" or source in ids else "invariant",
                name=source_port if source == "$in" or source in ids else source,
            )
            source_deps = () if source == "$in" or source not in ids else (source_port,)
            routes.append(
                RowRouteClosure(
                    authored_id=entry.id,
                    source_port=source_port,
                    branches=tuple(
                        RowRouteBranch(
                            branch=branch,
                            step_id=ids[f"{entry.id}.{branch}"],
                        )
                        for branch in entry.branches
                    ),
                    error_branch=bool(entry.error_branch),
                )
            )
            for branch in entry.branches:
                branch_doc = LambdaDoc(
                    id=f"{entry.id}.{branch}",
                    op="LambdaOp",
                    inputs=list(entry.inputs),
                    mode=PythonMode.LIST,
                    fn_name=f"route_{branch}",
                    code=branch_lambda_code(entry, branch),
                    clears_markers=branch != ERROR_BRANCH,
                )
                steps.append(
                    RowStep(
                        step_id=ids[branch_doc.id],
                        authored_id=branch_doc.id,
                        op=branch_doc,
                        inputs=(source_slot,),
                        requirement=requirement_for(branch_doc),
                        dependencies=source_deps,
                        clears_markers=branch_doc.clears_markers,
                    )
                )
            continue
        step_op = _body_step(repeat.id, entry)
        if step_op is None:
            raise ValueError(
                f"RepeatOp '{repeat.id}' body op '{entry.id}' is not a supported"
                " row body step"
            )
        slots: list[RowInputSlot] = []
        deps: list[str] = []
        for ref in entry.inputs:
            if ref == "$in":
                slots.append(RowInputSlot(kind="port", name=CARRY_PORT))
            elif ref in ids:
                slots.append(RowInputSlot(kind="port", name=ids[ref]))
                deps.append(ids[ref])
            else:
                slots.append(RowInputSlot(kind="invariant", name=ref))
        condition = getattr(entry, "condition", None)
        rewritten: dict[str, str] | None = None
        if isinstance(condition, dict):
            node = condition.get("node")
            if isinstance(node, str):
                rewritten = {**condition, "node": ids.get(node, node)}
            else:
                rewritten = dict(condition)
        steps.append(
            RowStep(
                step_id=ids[entry.id],
                authored_id=entry.id,
                op=step_op,
                inputs=tuple(slots),
                requirement=requirement_for(step_op),
                dependencies=tuple(dict.fromkeys(deps)),
                condition=rewritten,
            )
        )
    output = ids.get(repeat.output)
    if output is None:
        raise ValueError(
            f"RepeatOp '{repeat.id}' output '{repeat.output}' is not an executable"
            " body op"
        )
    for route in routes:
        closure: dict[str, list[str]] = {b.branch: [] for b in route.branches}
        for step in steps:
            for slot in step.inputs:
                for branch_item in route.branches:
                    if slot.name == branch_item.step_id:
                        closure[branch_item.branch].append(step.step_id)
        rebuilt = tuple(
            branch_item.model_copy(
                update={"closure": tuple(closure[branch_item.branch])}
            )
            for branch_item in route.branches
        )
        routes[routes.index(route)] = route.model_copy(update={"branches": rebuilt})
    invariants = tuple(
        RowInvariantBinding(name=name, node=node)
        for name, node in invariant_nodes.items()
    )
    return RowRepeatPlan(
        plan_id=plan_id,
        authored_id=repeat.id,
        input_id=input_id,
        gather_id=gather_id,
        invariants=invariants,
        key=key,
        until=until,
        max_iter=limit,
        attempt_seconds=(seconds[0], seconds[1]),
        steps=tuple(steps),
        routes=tuple(routes),
        output=RowPort(port=output),
    )


PlanMap = Annotated[dict[str, RowRepeatPlan], Field(default_factory=dict)]
"""The row-repeat plans of one job, keyed by each repeat's internal id."""
