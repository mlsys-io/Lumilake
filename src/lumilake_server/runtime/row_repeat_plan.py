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

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lumilake_server.data_specs import (
    GpuRequest,
    KeySeed,
    NodeColumn,
    NodeRead,
    PythonMode,
)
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
    RowRepeatOp,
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


class RowTaskType(StrEnum):
    """The FlowMesh task type a row body step runs as."""

    PYTHON = "python"
    INFERENCE = "inference"
    API = "api"
    EMBEDDING = "embedding"
    CLASSIFICATION = "classification"
    OMNI_TEXT2IMAGE = "omni_text2image"


class RowBackend(StrEnum):
    """The executor backend a row body step runs on."""

    PYTHON = "python"
    VLLM = "vllm"
    API = "api"
    OMNI = "omni"
    TRANSFORMERS = "transformers"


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

    task_type: RowTaskType = RowTaskType.PYTHON
    backend: RowBackend = RowBackend.PYTHON
    model: str | None = None
    mode: PythonMode | None = None
    """The Lambda mode (``list``, ``row``, ...), or None for a non-Lambda step."""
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
        elif isinstance(entry, (RepeatOp, RowRepeatOp)):
            raise ValueError(
                f"repeat '{repeat_id}' body op '{entry.id}' is a nested"
                " RepeatOp, which a row body does not admit"
            )
        else:
            ids[entry.id] = row_step_id(repeat_id, entry.id)
    return ids


_BODY_STEP_TYPES = (
    LambdaDoc,
    ChatDoc,
    CompletionDoc,
    VisionDoc,
    ClassificationDoc,
    EmbeddingDoc,
    ImageGenDoc,
    FormatDoc,
    HttpFetchDoc,
)


def _condition_of(entry: BodyStep) -> dict[str, str] | None:
    """The body condition a chat step carries, or ``None``."""
    if isinstance(entry, ChatDoc):
        return entry.condition
    return None


def _body_step(entry: DocumentOp) -> BodyStep | None:
    """``entry`` as a typed executable body step, or None for any other op."""
    if isinstance(entry, _BODY_STEP_TYPES):
        return entry
    return None


def chat_slot_refs(entry: ChatDoc) -> list[str]:
    """The authored body ids a rowwise chat's columns, seed and messages read."""
    refs: list[str] = []
    messages = entry.rowwise_messages
    if messages is not None and messages.node is not None:
        refs.append(messages.node)
    for column in entry.rowwise_columns or []:
        if isinstance(column, NodeColumn) and column.node not in refs:
            refs.append(column.node)
    seed = entry.rowwise_seed
    if isinstance(seed, NodeRead) and not isinstance(seed, KeySeed):
        if seed.node not in refs:
            refs.append(seed.node)
    return refs


def requirement_for(entry: BodyStep) -> RowResourceRequirement:
    """The existing resource facts of one typed body op as a typed requirement."""
    if isinstance(entry, LambdaDoc):
        return RowResourceRequirement(
            task_type=RowTaskType.PYTHON,
            backend=RowBackend.PYTHON,
            mode=entry.mode,
            memory_mb=entry.memory_mb,
            timeout_s=entry.timeout_s,
            image=entry.image,
            gpu=entry.gpu,
        )
    if isinstance(entry, (ChatDoc, VisionDoc, CompletionDoc)):
        external = entry.config.api is not None
        return RowResourceRequirement(
            task_type=RowTaskType.API if external else RowTaskType.INFERENCE,
            backend=RowBackend.API if external else RowBackend.VLLM,
            model=entry.config.model,
            gpu_memory_utilization=(
                None if external else entry.config.gpu_memory_utilization
            ),
        )
    if isinstance(entry, ImageGenDoc):
        return RowResourceRequirement(
            task_type=RowTaskType.OMNI_TEXT2IMAGE,
            backend=RowBackend.OMNI,
            model=entry.config.model,
            gpu_memory_utilization=entry.config.gpu_memory_utilization,
        )
    if isinstance(entry, EmbeddingDoc):
        return RowResourceRequirement(
            task_type=RowTaskType.EMBEDDING,
            backend=RowBackend.VLLM,
            model=entry.config.model,
            gpu_memory_utilization=entry.config.gpu_memory_utilization,
        )
    if isinstance(entry, ClassificationDoc):
        backend = (
            RowBackend.VLLM
            if entry.config.backend.value == RowBackend.VLLM.value
            else RowBackend.TRANSFORMERS
        )
        return RowResourceRequirement(
            task_type=RowTaskType.CLASSIFICATION,
            backend=backend,
            model=entry.config.model,
        )
    if isinstance(entry, HttpFetchDoc):
        return RowResourceRequirement(
            task_type=RowTaskType.API,
            backend=RowBackend.API,
            timeout_s=float(entry.config.timeout_sec),
        )
    return RowResourceRequirement()


def plan_from_repeat(
    repeat: RowRepeatOp,
    plan_id: str,
    input_id: str,
    gather_id: str,
    invariant_nodes: dict[str, str],
) -> RowRepeatPlan:
    """Build the deterministic plan skeleton of one keyed repeat."""
    first_s, second_s = repeat.attempt_seconds
    body = tuple(repeat.body)
    ids = body_step_ids(plan_id, body)
    steps: list[RowStep] = []
    routes: list[RowRouteClosure] = []
    for entry in body:
        if isinstance(entry, (RepeatOp, RowRepeatOp)):
            raise ValueError(
                f"RepeatOp '{repeat.id}' body op '{entry.id}' is a nested RepeatOp,"
                " which a row body does not admit"
            )
        if isinstance(entry, RouterOp):
            source = entry.inputs[0] if entry.inputs else "$in"
            source_port = CARRY_PORT if source == "$in" else ids.get(source, "")
            if not source_port:
                raise ValueError(
                    f"RepeatOp '{repeat.id}' router '{entry.id}' reads unknown"
                    f" body op '{source}'"
                )
            source_slot = RowInputSlot(kind="port", name=source_port)
            source_deps = () if source == "$in" else (source_port,)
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
        step_op = _body_step(entry)
        if step_op is None:
            raise ValueError(
                f"RepeatOp '{repeat.id}' body op '{entry.id}' is not a supported"
                " row body step"
            )
        slots: list[RowInputSlot] = []
        deps: list[str] = []
        auth_refs = list(entry.inputs)
        if isinstance(step_op, ChatDoc):
            for ref in chat_slot_refs(step_op):
                if ref not in auth_refs:
                    auth_refs.append(ref)
        for ref in auth_refs:
            if ref == "$in":
                slots.append(RowInputSlot(kind="port", name=CARRY_PORT))
            elif ref in ids:
                slots.append(RowInputSlot(kind="port", name=ids[ref]))
                deps.append(ids[ref])
            else:
                slots.append(RowInputSlot(kind="invariant", name=ref))
        condition = _condition_of(step_op)
        rewritten: dict[str, str] | None = None
        if condition is not None:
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
    closed_routes: list[RowRouteClosure] = []
    for route in routes:
        closure: dict[str, list[str]] = {b.branch: [] for b in route.branches}
        for step in steps:
            for slot in step.inputs:
                for branch_item in route.branches:
                    if slot.name == branch_item.step_id:
                        closure[branch_item.branch].append(step.step_id)
        closed_routes.append(
            route.model_copy(
                update={
                    "branches": tuple(
                        branch_item.model_copy(
                            update={"closure": tuple(closure[branch_item.branch])}
                        )
                        for branch_item in route.branches
                    )
                }
            )
        )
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
        key=repeat.key,
        until=repeat.until,
        max_iter=repeat.max_iter,
        attempt_seconds=(float(first_s), float(second_s)),
        steps=tuple(steps),
        routes=tuple(closed_routes),
        output=RowPort(port=output),
    )


class RowPlacement(BaseModel):
    """The worker each typed step of one plan runs on, bound once per job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_id: str
    step_workers: dict[str, str]
    """Private step id to worker id, every step and conditional branch included."""


PlanMap = Annotated[dict[str, RowRepeatPlan], Field(default_factory=dict)]
"""The row-repeat plans of one job, keyed by each repeat's internal id."""
