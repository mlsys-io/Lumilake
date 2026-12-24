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

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import (
    GpuRequest,
    JoinCardinality,
    JoinHow,
    KeySeed,
    LiteralColumn,
    NodeColumn,
    NodeRead,
    OnMissing,
    Pairing,
    PythonMode,
)
from lumilake_server.ops.entries import OpEntry
from lumilake_server.ops.router_ops import ERROR_BRANCH, branch_lambda_code
from lumilake_server.parser import keyed_seed
from lumilake_server.parser.common import make_id
from lumilake_server.parser.constructs import (
    INPUT_REF,
    ChatDoc,
    ClassificationDoc,
    CompletionDoc,
    DocumentOp,
    EmbeddingDoc,
    FormatDoc,
    HttpFetchDoc,
    ImageGenDoc,
    JoinOpEntry,
    LambdaDoc,
    RepeatOp,
    RouterOp,
    RowRepeatOp,
    VisionDoc,
)
from lumilake_server.runtime.row_steps import OUTSTANDING_CAP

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
    | JoinOpEntry
)
"""One typed body op; a router is expanded into branch steps."""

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


class RowRouteChat(BaseModel):
    """A rowwise chat step that reads one router branch as its only row source."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str
    router_id: str
    """The authored id of the body router this chat reads its rows from."""
    branch: str
    branch_port: str
    """The private step id of the selector whose result is this chat's row source."""


class RowJoinAttach(BaseModel):
    """One attach field of a lowered singleton join: its chat column and base."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    join_id: str
    """The private step id of the lowered join step."""
    field: str
    value_port: str
    """The private step id of the chat whose cell attaches."""
    source_port: str
    """The private step id of the column holding the rows it attaches to."""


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
    route_chats: tuple[RowRouteChat, ...] = ()
    joins: tuple[RowJoinAttach, ...] = ()
    carry_port: RowPort = RowPort(port=CARRY_PORT)
    output: RowPort
    job_seed: StrictInt | None = None
    """The job seed the plan's keyed body steps draw under.

    ``None`` is admitted only when no body step declares a keyed seed.
    """
    active_attempts: int = 64
    outstanding_cap: int = OUTSTANDING_CAP

    @model_validator(mode="after")
    def _check(self) -> Self:
        step_ids = [step.step_id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError(f"row repeat '{self.authored_id}' has duplicate step ids")
        known = set(step_ids)
        invariant_names = {item.name for item in self.invariants}
        by_authored: dict[str, RowStep] = {}
        for step in self.steps:
            if step.authored_id in by_authored:
                raise ValueError(
                    f"row repeat '{self.authored_id}' has duplicate authored step"
                    f" ids '{step.authored_id}'"
                )
            by_authored[step.authored_id] = step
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
            check_keyed_step(self, step, by_authored)
        if any(_seeded_op(step.op) for step in self.steps) and self.job_seed is None:
            raise ValueError(
                f"row repeat '{self.authored_id}' declares a keyed seed but its"
                " plan carries no job seed"
            )
        if self.output.port != CARRY_PORT and self.output.port not in known:
            raise ValueError(
                f"row repeat '{self.authored_id}' output port '{self.output.port}'"
                " is unknown"
            )
        by_id = {step.step_id: step for step in self.steps}
        for route in self.routes:
            if route.source_port != CARRY_PORT and route.source_port not in known:
                raise ValueError(
                    f"row repeat '{self.authored_id}' router '{route.authored_id}'"
                    f" reads unknown port '{route.source_port}'"
                )
            if route.error_branch:
                raise ValueError(
                    f"row repeat '{self.authored_id}' router '{route.authored_id}':"
                    " an error branch is not admitted in a row body"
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
        route_by_selector: dict[str, RowRouteClosure] = {
            branch.step_id: route for route in self.routes for branch in route.branches
        }
        if len(route_by_selector) != sum(len(route.branches) for route in self.routes):
            raise ValueError(
                f"row repeat '{self.authored_id}': a router branch selector is listed"
                " twice"
            )
        for route in self.routes:
            if route.source_port in route_by_selector:
                raise ValueError(
                    f"row repeat '{self.authored_id}' router '{route.authored_id}':"
                    " a nested route is not admitted in a row body"
                )
        for chat in self.route_chats:
            if chat.step_id not in known:
                raise ValueError(
                    f"row repeat '{self.authored_id}' route chat step"
                    f" '{chat.step_id}' is unknown"
                )
            selector = route_by_selector.get(chat.branch_port)
            if selector is None or selector.authored_id != chat.router_id:
                raise ValueError(
                    f"row repeat '{self.authored_id}' route chat step"
                    f" '{chat.step_id}' must read only its branch port"
                )
            selector_branch = next(
                (
                    branch.branch
                    for branch in selector.branches
                    if branch.step_id == chat.branch_port
                ),
                None,
            )
            if selector_branch != chat.branch:
                raise ValueError(
                    f"row repeat '{self.authored_id}' route chat step"
                    f" '{chat.step_id}' reads branch '{chat.branch}' of router"
                    f" '{chat.router_id}', which is not its selector"
                )
            step = by_id[chat.step_id]
            if not isinstance(step.op, ChatDoc):
                raise ValueError(
                    f"row repeat '{self.authored_id}' route chat step"
                    f" '{step.authored_id}' is not a chat step"
                )
            authored_branch = (
                f"{selector.authored_id}{ROW_BRANCH_SEPARATOR}{chat.branch}"
            )
            sources = chat_row_sources(step.op)
            if sources not in ([authored_branch], [chat.branch_port]):
                raise ValueError(
                    f"row repeat '{self.authored_id}' route chat step"
                    f" '{step.authored_id}' must read only its branch port"
                )
        seen_attach: set[tuple[str, str]] = set()
        for attach in self.joins:
            if attach.join_id not in known:
                raise ValueError(
                    f"row repeat '{self.authored_id}' join attach field"
                    f" '{attach.field}' names unknown join step '{attach.join_id}'"
                )
            if (attach.join_id, attach.field) in seen_attach:
                raise ValueError(
                    f"row repeat '{self.authored_id}' join attach field"
                    f" '{attach.field}' is listed twice"
                )
            seen_attach.add((attach.join_id, attach.field))
            join = by_id[attach.join_id]
            if not isinstance(join.op, JoinOpEntry):
                raise ValueError(
                    f"row repeat '{self.authored_id}' join step"
                    f" '{join.authored_id}' is not a join step"
                )
            ports = [slot.name for slot in join.inputs]
            if attach.value_port not in ports or attach.source_port not in ports:
                raise ValueError(
                    f"row repeat '{self.authored_id}' join step"
                    f" '{join.authored_id}' attach field '{attach.field}' names a"
                    " port the join does not list"
                )
        return self


def _seeded_op(op: PlanBodyOp) -> KeySeed | None:
    """The key form ``op`` carries, or ``None`` when it declares none."""
    if isinstance(op, LambdaDoc):
        seed = op.seed
    elif isinstance(op, ChatDoc):
        seed = op.rowwise_seed
    else:
        return None
    return seed if isinstance(seed, KeySeed) else None


def check_keyed_step(
    plan: RowRepeatPlan, step: RowStep, by_authored: dict[str, RowStep]
) -> None:
    """Validate a keyed seed against the step's actual bound row source."""
    spec = _seeded_op(step.op)
    if spec is None:
        return
    where = f"row repeat '{plan.authored_id}' step '{step.authored_id}'"
    if spec.pairing is not Pairing.UNIQUE:
        raise ValueError(
            f"{where}: a keyed seed in a row body must pair uniquely per row;"
            f" pairing '{spec.pairing.value}' is not admitted"
        )
    parts = _key_parts_or_refuse(spec, where)
    if parts != [plan.key]:
        raise ValueError(
            f"{where}: keyed seed path '{spec.key.path}' must read the repeat"
            f" key '{plan.key}'"
        )
    if isinstance(step.op, LambdaDoc):
        _check_seeded_lambda(step.op, step, spec, by_authored, where)
        return
    if isinstance(step.op, ChatDoc):
        _check_seeded_chat(step, spec, by_authored, where)


def _key_parts_or_refuse(spec: KeySeed, where: str) -> list[str | int]:
    """The key path's parts below ``items``, refusing a malformed path."""
    try:
        return keyed_seed.key_parts(spec.key.path)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def _check_bound_source(
    step: RowStep,
    spec: KeySeed,
    by_authored: dict[str, RowStep],
    where: str,
) -> None:
    """The sole input slot must bind the declared key source, not a substitute."""
    if len(step.inputs) != 1 or step.inputs[0].kind != "port":
        raise ValueError(
            f"{where}: a keyed step reads exactly one row source port, got"
            f" {[(slot.kind, slot.name) for slot in step.inputs]!r}"
        )
    source = spec.key.node
    slot = step.inputs[0]
    if source == INPUT_REF:
        if slot.name != CARRY_PORT:
            raise ValueError(
                f"{where}: keyed seed reads '{source}', but its slot reads port"
                f" '{slot.name}'"
            )
        if step.dependencies:
            raise ValueError(
                f"{where}: a carry-bound keyed seed takes no step dependency, got"
                f" {list(step.dependencies)!r}"
            )
        return
    producer = by_authored.get(source)
    if producer is None:
        raise ValueError(f"{where}: keyed seed reads unknown body source '{source}'")
    if slot.name != producer.step_id:
        raise ValueError(
            f"{where}: keyed seed reads '{source}', but its slot reads port"
            f" '{slot.name}'"
        )
    if producer.step_id not in step.dependencies:
        raise ValueError(
            f"{where}: keyed seed reads '{source}' without a dependency on its"
            " private port"
        )


def _check_seeded_lambda(
    op: LambdaDoc,
    step: RowStep,
    spec: KeySeed,
    by_authored: dict[str, RowStep],
    where: str,
) -> None:
    """A seeded row-mode Lambda reads one input list, the key's source."""
    if op.mode is not PythonMode.ROW:
        raise ValueError(
            f"{where}: a keyed seed needs a row-mode LambdaOp, got mode"
            f" '{op.mode.value}'"
        )
    authored = list(op.inputs)
    if len(authored) != 1:
        raise ValueError(
            f"{where}: a seeded row-mode LambdaOp takes exactly one row input,"
            f" got {len(authored)}"
        )
    if spec.key.node != authored[0]:
        raise ValueError(
            f"{where}: keyed seed reads '{spec.key.node}', which is not the"
            f" step's sole row source '{authored[0]}'"
        )
    _check_bound_source(step, spec, by_authored, where)


def _effective_sampling(config: GenerationConfig, where: str) -> dict[str, Any]:
    """The merged sampler options one keyed chat request would carry."""
    try:
        return config.inference_spec()
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def _check_seeded_chat(
    step: RowStep,
    spec: KeySeed,
    by_authored: dict[str, RowStep],
    where: str,
) -> None:
    """A seeded chat reads one row source carrying its key, one sample per row."""
    op = step.op
    if not isinstance(op, ChatDoc):
        return
    if op.rowwise_messages is not None:
        raise ValueError(
            f"{where}: a keyed seed is not admitted beside rowwise_messages"
        )
    sampling = _effective_sampling(op.config, where)
    samples = sampling.get("n")
    if samples is not None and (isinstance(samples, bool) or samples != 1):
        raise ValueError(f"{where}: a keyed seed needs n 1, got {samples!r}")
    beams = sampling.get("num_beams")
    if beams is not None and (isinstance(beams, bool) or beams > 1):
        raise ValueError(
            f"{where}: a keyed seed is not admitted with num_beams {beams!r}"
        )
    if sampling.get("use_beam_search"):
        raise ValueError(f"{where}: a keyed seed is not admitted with beam search")
    sources = chat_row_sources(op)
    if len(sources) != 1:
        raise ValueError(
            f"{where}: a keyed chat reads exactly one row source, got {sources!r}"
        )
    source = sources[0]
    if spec.key.node != source:
        raise ValueError(
            f"{where}: keyed seed reads '{spec.key.node}', which is not the"
            f" chat's row source '{source}'"
        )
    _check_bound_source(step, spec, by_authored, where)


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
    """The body condition a step carries, as ``node``/``field``/``equals``."""
    if not isinstance(entry, OpEntry) or entry.condition is None:
        return None
    return dict(entry.condition.model_dump())


def _body_step(entry: DocumentOp) -> BodyStep | None:
    """``entry`` as a typed executable body step, or None for any other op."""
    if isinstance(entry, _BODY_STEP_TYPES):
        return entry
    return None


def chat_row_sources(op: ChatDoc) -> list[str]:
    """The distinct nodes a rowwise chat reads its row set from, in order."""
    nodes: list[str] = []
    messages = op.rowwise_messages
    if (
        messages is not None
        and messages.node is not None
        and messages.node not in nodes
    ):
        nodes.append(messages.node)
    for column in op.rowwise_columns or []:
        if isinstance(column, NodeColumn) and column.node not in nodes:
            nodes.append(column.node)
    seed = op.rowwise_seed
    if isinstance(seed, NodeRead) and not isinstance(seed, KeySeed):
        if seed.node not in nodes:
            nodes.append(seed.node)
    return nodes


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
    job_seed: int = 0,
) -> RowRepeatPlan:
    """Build the deterministic plan skeleton of one keyed repeat."""
    first_s, second_s = repeat.attempt_seconds
    body = tuple(repeat.body)
    ids = body_step_ids(plan_id, body)
    steps: list[RowStep] = []
    routes: list[RowRouteClosure] = []
    joins: list[RowJoinAttach] = []
    body_by_id = {entry.id: entry for entry in body}
    routers_by_source: dict[str, list[RouterOp]] = {}
    seen_body: set[str] = set()
    for entry in body:
        if isinstance(entry, RouterOp) and entry.inputs:
            routers_by_source.setdefault(entry.inputs[0], []).append(entry)
    for entry in body:
        if entry.id in seen_body:
            raise ValueError(
                f"RepeatOp '{repeat.id}' body op '{entry.id}' is duplicated"
            )
        seen_body.add(entry.id)
        if isinstance(entry, (RepeatOp, RowRepeatOp)):
            raise ValueError(
                f"RepeatOp '{repeat.id}' body op '{entry.id}' is a nested RepeatOp,"
                " which a row body does not admit"
            )
        if isinstance(entry, JoinOpEntry):
            step, attaches = _lower_join(
                repeat, entry, ids, body_by_id, routers_by_source
            )
            steps.append(step)
            joins.extend(attaches)
            continue
        if isinstance(entry, RouterOp):
            source = entry.inputs[0] if entry.inputs else "$in"
            if source != "$in" and source not in body_by_id:
                raise ValueError(
                    f"RepeatOp '{repeat.id}' router '{entry.id}' reads '{source}',"
                    " which is not a body op; a nested route is not admitted"
                )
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
        condition_dep: tuple[str, ...] = ()
        if condition is not None:
            node = condition.get("node")
            if isinstance(node, str):
                if node == INPUT_REF:
                    rewritten = {**condition, "node": CARRY_PORT}
                elif node in ids:
                    rewritten = {**condition, "node": ids[node]}
                    condition_dep = (ids[node],)
                else:
                    rewritten = dict(condition)
            else:
                rewritten = dict(condition)
        steps.append(
            RowStep(
                step_id=ids[entry.id],
                authored_id=entry.id,
                op=step_op,
                inputs=tuple(slots),
                requirement=requirement_for(step_op),
                dependencies=tuple(dict.fromkeys([*deps, *condition_dep])),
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
    route_chats: list[RowRouteChat] = []
    for route in closed_routes:
        branches = {branch.step_id: branch.branch for branch in route.branches}
        for step in steps:
            if not isinstance(step.op, ChatDoc):
                continue
            sources = [slot.name for slot in step.inputs if slot.kind == "port"]
            if len(sources) != 1 or sources[0] not in branches:
                continue
            authored_sources = chat_row_sources(step.op)
            if [ids.get(ref) for ref in authored_sources] != [sources[0]]:
                continue
            route_chats.append(
                RowRouteChat(
                    step_id=step.step_id,
                    router_id=route.authored_id,
                    branch=branches[sources[0]],
                    branch_port=sources[0],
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
        route_chats=tuple(route_chats),
        joins=tuple(joins),
        output=RowPort(port=output),
        job_seed=job_seed,
    )


def _join_attaches(
    repeat: RowRepeatOp,
    entry: JoinOpEntry,
    ids: Mapping[str, str],
    body_by_id: Mapping[str, DocumentOp],
    routers_by_source: Mapping[str, list[RouterOp]],
) -> tuple[list[str], list[tuple[str, str, str]]]:
    """The lowerable join's row column ports, attach ports and where text.

    Rejects every shape outside the admitted local singleton join: ``left``,
    ``one_to_one``, one ``by`` path, no ``row_key``, ``require_match`` false and
    ``null_fill``; the first column is the singleton base, every other row
    column is a branch of one router over that base, and every attach target is
    a listed direct rowwise chat over exactly one listed row column.
    """
    where = f"RepeatOp '{repeat.id}' JoinOp '{entry.id}'"
    if entry.how is not JoinHow.LEFT:
        raise ValueError(f"{where}: how '{entry.how.value}' is not admitted; use left")
    if entry.cardinality is not JoinCardinality.ONE_TO_ONE:
        raise ValueError(
            f"{where}: cardinality '{entry.cardinality.value}' is not admitted;"
            " use one_to_one"
        )
    if entry.row_key is not None:
        raise ValueError(f"{where}: row_key is not admitted in a row body")
    if len(entry.by) != 1:
        raise ValueError(f"{where}: by must be one path, got {entry.by!r}")
    if entry.require_match:
        raise ValueError(f"{where}: require_match is not admitted; keep it false")
    if entry.on_missing is not OnMissing.NULL_FILL:
        raise ValueError(
            f"{where}: on_missing '{entry.on_missing.value}' is not admitted; use"
            " null_fill"
        )
    if not entry.inputs:
        raise ValueError(f"{where}: needs at least one input")
    if len(set(entry.inputs)) != len(entry.inputs):
        raise ValueError(f"{where}: lists an input twice: {entry.inputs!r}")
    for ref in entry.inputs:
        if ref not in ids or ref == "$in":
            raise ValueError(f"{where}: references unknown or forward id '{ref}'")
    targets: dict[str, str] = {}
    for field, target in entry.attach.items():
        if target not in entry.inputs:
            raise ValueError(
                f"{where} attach field {field!r}: target '{target}' is not listed in"
                " its inputs"
            )
        if target in targets.values():
            raise ValueError(
                f"{where} attach field {field!r}: target '{target}' attaches more"
                " than once"
            )
        targets[field] = target
    columns = [ref for ref in entry.inputs if ref not in targets.values()]
    if not columns:
        raise ValueError(f"{where}: needs a row column besides its attach targets")
    base = columns[0]
    allowed_ports = {ids[base]}
    router_ids = {router.id for router in routers_by_source.get(base, [])}
    for other in columns[1:]:
        owner = other.split(".", 1)[0]
        if "." not in other or owner not in router_ids:
            raise ValueError(
                f"{where}: row column '{other}' is not a router branch of the base"
                f" '{base}'"
            )
        allowed_ports.add(ids[other])
    attaches: list[tuple[str, str, str]] = []
    for field, target in targets.items():
        if target not in body_by_id:
            raise ValueError(
                f"{where} attach field {field!r}: target '{target}' is not a direct"
                " rowwise chat body op"
            )
        op = body_by_id[target]
        if not isinstance(op, ChatDoc) or not _direct_row_chat(op):
            raise ValueError(
                f"{where} attach field {field!r}: target '{target}' is not a direct"
                " rowwise chat over one row column"
            )
        sources = chat_row_sources(op)
        if len(sources) != 1:
            raise ValueError(
                f"{where} attach field {field!r}: target '{target}' reads ambiguous"
                f" row sources {sources!r}"
            )
        source = sources[0]
        if source not in columns or source == target:
            raise ValueError(
                f"{where} attach field {field!r}: target '{target}' reads row column"
                f" '{source}', which is not one of the listed row columns"
            )
        if source != base and ids[source] not in allowed_ports:
            raise ValueError(
                f"{where} attach field {field!r}: target '{target}' reads row column"
                f" '{source}', which is not the base's router output"
            )
        source_owner = source.split(".", 1)[0] if "." in source else ""
        if source_owner and source_owner not in router_ids:
            raise ValueError(
                f"{where}: row column '{source}' is not a router branch of the base"
                f" '{base}'"
            )
        attaches.append((field, ids[target], ids[source]))
    return [ids[ref] for ref in columns], attaches


def _direct_row_chat(op: ChatDoc) -> bool:
    """Whether ``op`` is a direct 1:1 rowwise chat over one row column."""
    if op.condition is not None:
        return False
    if op.aggregate_table:
        return False
    if any(isinstance(col, LiteralColumn) for col in op.rowwise_columns or []):
        return False
    if op.rowwise_messages is not None:
        return True
    return op.rowwise_template is not None and bool(op.rowwise_columns)


def _lower_join(
    repeat: RowRepeatOp,
    entry: JoinOpEntry,
    ids: Mapping[str, str],
    body_by_id: Mapping[str, DocumentOp],
    routers_by_source: Mapping[str, list[RouterOp]],
) -> tuple[RowStep, list[RowJoinAttach]]:
    """Lower one admitted singleton join to a plan step the controller runs."""
    columns, attaches = _join_attaches(
        repeat, entry, ids, body_by_id, routers_by_source
    )
    step_id = ids[entry.id]
    slots = tuple(RowInputSlot(kind="port", name=ids[ref]) for ref in entry.inputs)
    step = RowStep(
        step_id=step_id,
        authored_id=entry.id,
        op=entry.model_copy(update={"inputs": list(entry.inputs), "attach": {}}),
        inputs=slots,
        requirement=RowResourceRequirement(),
        dependencies=tuple(dict.fromkeys(slot.name for slot in slots)),
        condition=_condition_of(entry),
    )
    rows = [
        RowJoinAttach(
            join_id=step_id,
            field=field,
            value_port=value_port,
            source_port=source_port,
        )
        for field, value_port, source_port in attaches
    ]
    return step, rows


class RowPlacement(BaseModel):
    """The worker each typed step of one plan runs on, bound once per job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_id: str
    step_workers: dict[str, str]
    """Private step id to worker id, every step and conditional branch included."""


PlanMap = Annotated[dict[str, RowRepeatPlan], Field(default_factory=dict)]
"""The row-repeat plans of one job, keyed by each repeat's internal id."""
