"""Lowering a typed YAML document into the format-agnostic op entries.

Each document op becomes its shared entry: its user-facing references are
pointed at the internal ids, and the producers the entry needs but the
document does not name (a MessageOp for a chat, a FormatOp around a bare
reference) are built here. Routers and repeats are rewritten first, so no
graph after this step sees them.
"""

from collections.abc import Iterator, Mapping, Sequence

from lumilake_server.data_specs import (
    ColumnTable,
    KeySeed,
    NodeColumn,
    NodeRead,
    PythonMode,
    RetrievalParam,
)
from lumilake_server.ops.data_ops import MessagePayload
from lumilake_server.ops.entries import (
    ChatOpEntry,
    ClassificationOpEntry,
    CompletionOpEntry,
    DataOpEntry,
    EmbeddingOpEntry,
    FormatOpEntry,
    HttpFetchOpEntry,
    ImageGenOpEntry,
    InputOpEntry,
    JoinOpEntry,
    LambdaOpEntry,
    MessageOpEntry,
    OpEntry,
    OpType,
    OutputOpEntry,
    ParseOpEntry,
    RetrievalOpEntry,
    VisionOpEntry,
    op_id_prefix,
)
from lumilake_server.ops.llm_ops import RowwiseMessages
from lumilake_server.ops.util_ops import check_seed_mode
from lumilake_server.parser import keyed_seed
from lumilake_server.parser.common import ParsedGraph, make_id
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
    LambdaDoc,
    RepeatOp,
    RouterOp,
    RowRepeatOp,
    VisionDoc,
)
from lumilake_server.parser.repeat import (
    CopyIdentity,
    Scoped,
    Unrolled,
    unroll_repeats,
)
from lumilake_server.parser.routers import expand_routers
from lumilake_server.parser.yaml_workflow import YamlOutput
from lumilake_server.runtime.row_repeat_plan import (
    RowRepeatPlan,
    plan_from_repeat,
    row_step_id,
)
from lumilake_server.utils.retrieval_spec import RetrievalSpec


class _Lowering:
    """One document's ids and the op entries built so far."""

    def __init__(
        self,
        scope: str,
        user_id_to_internal: Mapping[str, str],
        graph_ops: dict[str, OpEntry],
        job_seed: int,
        round_number: int | None,
        copies: dict[str, CopyIdentity],
    ) -> None:
        self.scope = scope
        self.user_id_to_internal = user_id_to_internal
        self.graph_ops = graph_ops
        self.job_seed = job_seed
        self.round_number = round_number
        self.copies = copies

    def internal(self, ref: str) -> str:
        return self.user_id_to_internal[ref]

    def user_id(self, internal: str) -> str:
        """The id the user wrote for one internal id, or the internal id itself."""
        for user, built in self.user_id_to_internal.items():
            if built == internal:
                return user
        return internal

    def built(self, op_id: str) -> OpEntry | None:
        return self.graph_ops.get(op_id)

    def queue(self, entry: OpEntry) -> None:
        self.graph_ops[entry.id] = entry


def lower_workflow(
    ops: Sequence[DocumentOp],
    inputs: dict[str, list[str]],
    outputs: Sequence[YamlOutput],
    scope: str,
    *,
    job_seed: int = 0,
    round_number: int | None = None,
) -> ParsedGraph:
    """One document's ops as a graph of entries, routers and repeats rewritten.

    ``job_seed`` and ``round_number`` are the workflow's draw and the dynamic
    round a key-form seed folds into its hash; the round is ``None`` outside
    one. A lowering reads them to render a key-form seed's row function.
    """
    unrolled = unroll_repeats(ops, set(inputs))
    if unrolled.keyed:
        return _lower_with_row_repeats(
            unrolled,
            inputs,
            outputs,
            scope,
            job_seed=job_seed,
            round_number=round_number,
        )
    expanded = expand_routers(unrolled.ops, unrolled.copied_routers)

    graph_ops: dict[str, OpEntry] = {}
    user_id_to_internal: dict[str, str] = {}

    for input_name in inputs:
        if input_name in user_id_to_internal:
            raise ValueError(f"duplicate id '{input_name}' (input collides with op)")
        op_id = make_id(scope, "input", input_name)
        graph_ops[op_id] = InputOpEntry(id=op_id, op=OpType.INPUT, name=input_name)
        user_id_to_internal[input_name] = op_id

    for entry in expanded:
        if entry.id in user_id_to_internal:
            raise ValueError(f"duplicate id '{entry.id}'")
        user_id_to_internal[entry.id] = make_id(scope, op_id_prefix(entry.op), entry.id)

    lowering = _Lowering(
        scope, user_id_to_internal, graph_ops, job_seed, round_number, unrolled.copies
    )
    pending = {entry.id: entry for entry in expanded}
    while pending:
        progress = False
        for user_id, entry in list(pending.items()):
            if isinstance(entry, RowRepeatOp):
                raise ValueError(
                    f"RepeatOp '{entry.id}' is a keyed row repeat, which is not"
                    " lowered by this path"
                )
            refs = unrolled.bind(user_id_to_internal, f"op '{user_id}'", user_id)
            missing = [ref for ref in entry.inputs if ref not in refs]
            if missing:
                raise ValueError(f"op '{user_id}' references unknown id(s): {missing}")
            if [ref for ref in entry.inputs if refs.target(ref) in pending]:
                continue
            lowered = _lower(entry, refs, lowering)
            if isinstance(entry, OpEntry) and entry.condition is not None:
                if entry.condition.node not in refs:
                    raise ValueError(
                        f"op '{user_id}' condition references unknown id"
                        f" '{entry.condition.node}'"
                    )
                condition = entry.condition.model_copy(
                    update={"node": refs[entry.condition.node]}
                )
                lowered = lowered.model_copy(update={"condition": condition})
            lowering.queue(lowered)
            pending.pop(user_id)
            progress = True
        if not progress:
            raise ValueError(f"cycle detected in YAML workflow ops: {sorted(pending)}")

    for out in outputs:
        where = f"output '{out.name}'"
        refs = unrolled.bind(user_id_to_internal, where, where)
        if out.ref not in refs:
            raise ValueError(f"output '{out.name}' references unknown id '{out.ref}'")
        op_id = make_id(scope, "output", out.name)
        if op_id in graph_ops:
            raise ValueError(f"duplicate output id derived for '{out.name}'")
        graph_ops[op_id] = OutputOpEntry(
            id=op_id,
            op=OpType.OUTPUT,
            inputs=[refs[out.ref]],
            name=out.name,
            path=out.path,
        )

    return ParsedGraph(ops=graph_ops, inputs=inputs, seed=job_seed)


_GATHER_CODE = "def gather_rows(args):\n    return args[0]\n"


def _lower_with_row_repeats(
    unrolled: Unrolled,
    inputs: dict[str, list[str]],
    outputs: Sequence[YamlOutput],
    scope: str,
    *,
    job_seed: int,
    round_number: int | None,
) -> ParsedGraph:
    """Lower a document holding keyed row repeats.

    Each keyed repeat's body becomes one ``RowRepeatPlan``; its id in the
    ordinary graph is the pass-through gather node the plan names. Every
    other op, including fixed-repeat copies and their routers, lowers as it
    does without row repeats.
    """
    expanded = expand_routers(unrolled.ops, unrolled.copied_routers)
    body_ids: set[str] = set()
    for repeat in unrolled.keyed.values():
        for item in repeat.body:
            body_ids.add(item.id)
            if isinstance(item, RouterOp):
                body_ids.update(f"{item.id}.{branch}" for branch in item.branches)

    graph_ops: dict[str, OpEntry] = {}
    user_id_to_internal: dict[str, str] = {}
    for input_name in inputs:
        if input_name in user_id_to_internal:
            raise ValueError(f"duplicate id '{input_name}' (input collides with op)")
        op_id = make_id(scope, "input", input_name)
        graph_ops[op_id] = InputOpEntry(id=op_id, op=OpType.INPUT, name=input_name)
        user_id_to_internal[input_name] = op_id

    for entry in expanded:
        if entry.id in user_id_to_internal or entry.id in body_ids:
            raise ValueError(f"duplicate id '{entry.id}'")
        user_id_to_internal[entry.id] = make_id(scope, op_id_prefix(entry.op), entry.id)

    for repeat_id in unrolled.keyed:
        gather_id = make_id(scope, "gather", repeat_id)
        user_id_to_internal[repeat_id] = gather_id

    lowering = _Lowering(
        scope, user_id_to_internal, graph_ops, job_seed, round_number, unrolled.copies
    )
    pending: dict[str, DocumentOp] = {
        entry.id: entry for entry in expanded if entry.id not in body_ids
    }
    _lower_pending(pending, unrolled, lowering)

    plans: dict[str, RowRepeatPlan] = {}
    for repeat_id, repeat in unrolled.keyed.items():
        plan = _lower_row_repeat(
            repeat,
            unrolled,
            lowering,
            user_id_to_internal=user_id_to_internal,
            gather_id=user_id_to_internal[repeat_id],
        )
        plans[plan.plan_id] = plan
        _queue_gather(plan, lowering)
    _check_repeat_cycles(unrolled.keyed, plans, user_id_to_internal)

    for out in outputs:
        where = f"output '{out.name}'"
        refs = unrolled.bind(user_id_to_internal, where, where)
        if out.ref not in refs:
            raise ValueError(f"output '{out.name}' references unknown id '{out.ref}'")
        op_id = make_id(scope, "output", out.name)
        if op_id in graph_ops:
            raise ValueError(f"duplicate output id derived for '{out.name}'")
        graph_ops[op_id] = OutputOpEntry(
            id=op_id,
            op=OpType.OUTPUT,
            inputs=[refs[out.ref]],
            name=out.name,
            path=out.path,
        )

    _check_graph_cycles(graph_ops)
    return ParsedGraph(ops=graph_ops, inputs=inputs, seed=job_seed, row_repeats=plans)


def _check_graph_cycles(graph_ops: dict[str, OpEntry]) -> None:
    """Refuse an op cycle in the lowered graph, including repeats' gathers."""
    visiting: set[str] = set()
    visited: set[str] = set()

    def walk(op_id: str, path: list[str]) -> None:
        if op_id in visiting:
            cycle = " -> ".join([*path[path.index(op_id) :], op_id])
            raise ValueError(f"cycle detected in YAML workflow ops: {cycle}")
        if op_id in visited:
            return
        visiting.add(op_id)
        for dep in graph_ops[op_id].inputs:
            if dep in graph_ops:
                walk(dep, [*path, op_id])
        visiting.remove(op_id)
        visited.add(op_id)

    for op_id in graph_ops:
        walk(op_id, [])


def _lower_pending(
    pending: dict[str, DocumentOp],
    unrolled: Unrolled,
    lowering: _Lowering,
) -> None:
    """Lower each pending op once the ops it reads are lowered."""
    while pending:
        progress = False
        for user_id, entry in list(pending.items()):
            if isinstance(entry, RowRepeatOp):
                raise ValueError(
                    f"RepeatOp '{entry.id}' is a keyed row repeat, which is not"
                    " lowered by this path"
                )
            refs = unrolled.bind(
                lowering.user_id_to_internal, f"op '{user_id}'", user_id
            )
            missing = [ref for ref in entry.inputs if ref not in refs]
            if missing:
                raise ValueError(f"op '{user_id}' references unknown id(s): {missing}")
            if [ref for ref in entry.inputs if refs.target(ref) in pending]:
                continue
            lowered = _lower(entry, refs, lowering)
            if isinstance(entry, OpEntry) and entry.condition is not None:
                if entry.condition.node not in refs:
                    raise ValueError(
                        f"op '{user_id}' condition references unknown id"
                        f" '{entry.condition.node}'"
                    )
                condition = entry.condition.model_copy(
                    update={"node": refs[entry.condition.node]}
                )
                lowered = lowered.model_copy(update={"condition": condition})
            lowering.queue(lowered)
            pending.pop(user_id)
            progress = True
        if not progress:
            raise ValueError(f"cycle detected in YAML workflow ops: {sorted(pending)}")


def _check_repeat_cycles(
    keyed: dict[str, RowRepeatOp],
    plans: dict[str, RowRepeatPlan],
    user_id_to_internal: Mapping[str, str],
) -> None:
    """Refuse keyed repeats whose inputs or invariants depend on each other."""
    gathers = {user_id_to_internal[rid]: rid for rid in keyed}
    deps: dict[str, set[str]] = {}
    for plan_id, plan in plans.items():
        repeat_deps: set[str] = set()
        if plan.input_id in gathers:
            repeat_deps.add(gathers[plan.input_id])
        for binding in plan.invariants:
            if binding.node in gathers:
                repeat_deps.add(gathers[binding.node])
        deps[plan.authored_id] = repeat_deps
    done: set[str] = set()
    pending = set(deps)
    while pending:
        ready = [rid for rid in pending if deps[rid] <= done]
        if not ready:
            named = ", ".join(f"'{rid}'" for rid in sorted(pending))
            raise ValueError(f"cycle detected between repeats {named}")
        done.update(ready)
        pending -= set(ready)


class _BodyIds(Mapping[str, str]):
    """The id map of one body op's lowering.

    Body ids resolve to their private step ids; an outer id resolves to its
    outer node and is recorded as a read-only invariant when the ordinary
    lowering reads it, so every reference kind the lowering binds becomes
    either a port or an invariant.
    """

    def __init__(
        self,
        outer: Mapping[str, str],
        body: dict[str, str],
        invariants: dict[str, str],
    ) -> None:
        self._outer = outer
        self._body = body
        self._invariants = invariants

    def __getitem__(self, ref: str) -> str:
        if ref in self._body:
            return self._body[ref]
        value = self._outer[ref]
        self._invariants.setdefault(ref, value)
        return value

    def __iter__(self) -> Iterator[str]:
        return iter({**self._body, **self._outer})

    def __len__(self) -> int:
        return len(set(self._body) | set(self._outer))


def _body_deps(
    repeat: RowRepeatOp, scoped: dict[str, Scoped], written: set[str]
) -> dict[str, set[str]]:
    """Each body op's body-id reads, refused on an unknown id."""
    authors = {item.id for item in repeat.body}
    deps: dict[str, set[str]] = {}
    for item in repeat.body:
        reads: set[str] = set()
        for ref in scoped[item.id].reads:
            if ref == INPUT_REF:
                continue
            if ref not in written:
                raise ValueError(
                    f"RepeatOp '{repeat.id}' body op '{item.id}' references unknown"
                    f" id '{ref}'"
                )
            owner = ref.split(".", 1)[0]
            if owner not in authors:
                raise ValueError(
                    f"RepeatOp '{repeat.id}' body op '{item.id}' references unknown"
                    f" id '{ref}'"
                )
            reads.add(owner)
        deps[item.id] = reads
    return deps


def _ordered_body(repeat: RowRepeatOp, deps: dict[str, set[str]]) -> list[DocumentOp]:
    """``repeat.body`` in an order where every body op's reads come first."""
    by_author = {item.id: item for item in repeat.body}
    ordered: list[DocumentOp] = []
    done: set[str] = set()
    pending = [item.id for item in repeat.body]
    while pending:
        ready = [rid for rid in pending if deps[rid] <= done]
        if not ready:
            cycle = ", ".join(f"'{rid}'" for rid in pending)
            raise ValueError(
                f"RepeatOp '{repeat.id}' body has a cycle among body ops: {cycle}"
            )
        for rid in ready:
            ordered.append(by_author[rid])
            done.add(rid)
        pending = [rid for rid in pending if rid not in done]
    return ordered


def _lower_row_repeat(
    repeat: RowRepeatOp,
    unrolled: Unrolled,
    lowering: _Lowering,
    *,
    user_id_to_internal: Mapping[str, str],
    gather_id: str,
) -> RowRepeatPlan:
    """One keyed repeat's body as its single, statically bound plan.

    Each body op is bound through the ordinary ``_lower`` with one scoped
    body view: body ids resolve to their private step ids, ``$in`` to the
    carry row, and every outer id it reads becomes a read-only invariant.
    """
    refs = unrolled.bind(user_id_to_internal, f"RepeatOp '{repeat.id}'", repeat.id)
    if repeat.input == repeat.id:
        raise ValueError(
            f"RepeatOp '{repeat.id}' input '{repeat.input}' reads the repeat itself"
        )
    if repeat.input not in refs:
        raise ValueError(f"RepeatOp '{repeat.id}' input '{repeat.input}' is unknown")
    input_id = refs[repeat.input]
    plan_id = make_id(lowering.scope, "repeat", repeat.id)
    nested = [
        item.id for item in repeat.body if isinstance(item, (RepeatOp, RowRepeatOp))
    ]
    if nested:
        raise ValueError(
            f"RepeatOp '{repeat.id}' body op '{nested[0]}' is a nested RepeatOp"
        )
    written = set(repeat.body_ids) | {
        f"{item.id}.{branch}"
        for item in repeat.body
        if isinstance(item, RouterOp)
        for branch in item.branches
    }
    step_ids: dict[str, str] = {}
    for item in repeat.body:
        step_ids[item.id] = row_step_id(plan_id, item.id)
        if isinstance(item, RouterOp):
            for branch in item.branches:
                branch_id = f"{item.id}.{branch}"
                step_ids[branch_id] = row_step_id(plan_id, branch_id)
    owners = {name: repeat.id for name in written}
    invariants: dict[str, str] = {}
    scoped: dict[str, Scoped] = {}
    bound_body: list[DocumentOp] = []
    for item in repeat.body:
        if isinstance(item, (RepeatOp, RowRepeatOp)):
            raise ValueError(
                f"RepeatOp '{repeat.id}' body op '{item.id}' is a nested RepeatOp"
            )
        where = f"RepeatOp '{repeat.id}' body op '{item.id}'"
        body_refs = Scoped(
            user_id_to_internal,
            where,
            owners,
            {},
            repeat.id,
            body_names=step_ids,
            invariants=invariants,
        )
        for ref in item.inputs:
            if ref == repeat.id:
                raise ValueError(f"{where} reads the repeat '{ref}' it belongs to")
            if ref not in body_refs:
                raise ValueError(f"{where} references unknown id '{ref}'")
            body_refs[ref]
        if isinstance(item, OpEntry) and item.condition is not None:
            node = item.condition.node
            if node not in body_refs:
                raise ValueError(f"{where} condition references unknown id '{node}'")
            body_refs[node]
        if isinstance(item, RouterOp):
            bound_item: DocumentOp = item
        else:
            body_lowering = _Lowering(
                lowering.scope,
                _BodyIds(user_id_to_internal, step_ids, invariants),
                dict(lowering.graph_ops),
                lowering.job_seed,
                lowering.round_number,
                lowering.copies,
            )
            try:
                lowered_entry = _lower(item, body_refs, body_lowering)
            except ValueError as exc:
                if str(exc).startswith(f"RepeatOp '{repeat.id}'"):
                    raise
                raise ValueError(f"{where}: {exc}") from exc
            bound_item = _with_bound_inputs(
                item,
                lowered_entry.inputs,
                step_ids,
                user_id_to_internal,
            )
        scoped[item.id] = body_refs
        bound_body.append(bound_item)
    deps = _body_deps(repeat, scoped, written)
    ordered = _ordered_body(repeat, deps)
    _check_row_body(repeat, written, deps, scoped)
    by_author = {item.id: item for item in bound_body}
    final_body = [by_author[item.id] for item in ordered]
    return plan_from_repeat(
        repeat.model_copy(update={"body": final_body}),
        plan_id=plan_id,
        input_id=input_id,
        gather_id=gather_id,
        invariant_nodes=invariants,
        job_seed=lowering.job_seed,
    )


def _with_bound_inputs(
    item: DocumentOp,
    bound_inputs: Sequence[str],
    step_ids: Mapping[str, str],
    outer: Mapping[str, str],
) -> DocumentOp:
    """``item`` with ``inputs`` naming every reference the lowering bound.

    The ordinary lowering returns the internal ids it read, including
    references that live outside ``inputs`` (a completion's prompt, a chat's
    column nodes). Naming their authored ids here keeps the plan's slots and
    its invariants in step with what the lowered op reads.
    """
    if isinstance(item, (RouterOp, RepeatOp, RowRepeatOp)):
        return item
    by_step = {step: author for author, step in step_ids.items()}
    by_outer = {internal: author for author, internal in outer.items()}
    authored = list(item.inputs)
    for ref in bound_inputs:
        if ref == INPUT_REF:
            name = INPUT_REF
        elif ref in by_step:
            name = by_step[ref]
        elif ref in by_outer:
            name = by_outer[ref]
        else:
            continue
        if name not in authored:
            authored.append(name)
    return item.model_copy(update={"inputs": authored})


def _check_row_body(
    repeat: RowRepeatOp,
    written: set[str],
    deps: dict[str, set[str]],
    scoped: dict[str, Scoped],
) -> None:
    """The output is a body op, not a router, and the body stays one DAG."""
    output = repeat.output
    if output not in written:
        raise ValueError(
            f"RepeatOp '{repeat.id}' output '{output}' is not one of its body ids"
        )
    if any(isinstance(item, RouterOp) and item.id == output for item in repeat.body):
        branches = next(
            item.branches
            for item in repeat.body
            if isinstance(item, RouterOp) and item.id == output
        )
        named = ", ".join(f"'{output}.{branch}'" for branch in branches)
        raise ValueError(
            f"RepeatOp '{repeat.id}' output '{output}' is a body router; name a"
            f" branch instead, one of {named}"
        )
    needed: set[str] = {output}
    stack = [output]
    while stack:
        node = stack.pop()
        for dep in deps.get(node, ()):
            if dep not in needed:
                needed.add(dep)
                stack.append(dep)
    for item in repeat.body:
        if item.id not in needed:
            raise ValueError(
                f"RepeatOp '{repeat.id}' body op '{item.id}' does not feed the"
                " output; a non-output observer is not admitted in a row body"
            )
    carry: set[str] = {item.id for item in repeat.body if scoped[item.id].uses_carry}
    changed = True
    while changed:
        changed = False
        for item in repeat.body:
            if item.id in carry:
                continue
            if deps.get(item.id, set()) & carry:
                carry.add(item.id)
                changed = True
    if output not in carry:
        raise ValueError(
            f"RepeatOp '{repeat.id}' body op '{output}' is not connected to the"
            " carry row ('$in')"
        )


def _queue_gather(plan: RowRepeatPlan, lowering: _Lowering) -> None:
    """Queue the pass-through Python node that publishes one gathered list."""
    deps = [plan.input_id, *(item.node for item in plan.invariants)]
    lowering.queue(
        LambdaOpEntry(
            id=plan.gather_id,
            op=OpType.LAMBDA,
            inputs=list(dict.fromkeys(deps)),
            fn_name="gather_rows",
            code=_GATHER_CODE,
            mode=PythonMode.LIST,
            clears_markers=True,
        )
    )


def _lower(entry: DocumentOp, refs: Scoped, lowering: _Lowering) -> OpEntry:
    """One document op as its shared entry, its references bound."""
    if isinstance(entry, RowRepeatOp):
        raise ValueError(
            f"RepeatOp '{entry.id}' is a keyed row repeat, which is not lowered by"
            " this path"
        )
    internal = lowering.internal(entry.id)
    input_ids = [refs[ref] for ref in entry.inputs]
    if isinstance(entry, DataOpEntry):
        return entry.model_copy(update={"id": internal, "inputs": []})
    if isinstance(entry, RetrievalOpEntry):
        spec = _bind_retrieval(entry.data_spec, entry.id, refs)
        return entry.model_copy(
            update={"id": internal, "inputs": input_ids, "data_spec": spec}
        )
    if isinstance(entry, MessageOpEntry):
        messages = [
            message.model_copy(
                update={
                    "content": lowering.user_id_to_internal.get(
                        message.content, message.content
                    )
                }
            )
            for message in entry.messages
        ]
        return entry.model_copy(
            update={"id": internal, "inputs": input_ids, "messages": messages}
        )
    if isinstance(entry, ChatDoc):
        return _chat(entry, refs, lowering)
    if isinstance(entry, VisionDoc):
        return _vision(entry, refs, lowering)
    if isinstance(entry, CompletionDoc):
        seed = _bind_rowwise_seed(entry, refs, lowering)
        return CompletionOpEntry(
            id=internal,
            op=OpType.COMPLETION,
            inputs=[refs[entry.prompt]]
            + ([seed.node] if seed and seed.node != refs[entry.prompt] else []),
            prompt=refs[entry.prompt],
            config=entry.config,
            cacheable=entry.cacheable,
            structural_outputs=entry.structural_outputs,
            rowwise_seed=seed,
        )
    if isinstance(entry, ImageGenDoc):
        content = _content_producer(entry.content, entry.id, refs, lowering)
        return ImageGenOpEntry(
            id=internal,
            op=OpType.IMAGE_GEN,
            inputs=[content],
            content=content,
            config=entry.config,
            cacheable=entry.cacheable,
        )
    if isinstance(entry, EmbeddingDoc):
        if entry.input not in refs:
            raise ValueError(
                f"EmbeddingOp '{entry.id}' input references unknown id {entry.input!r}"
            )
        content = refs[entry.input]
        return EmbeddingOpEntry(
            id=internal,
            op=OpType.EMBEDDING,
            inputs=[content],
            content=content,
            config=entry.config,
            cacheable=entry.cacheable,
        )
    if isinstance(entry, ClassificationDoc):
        if entry.query not in refs:
            raise ValueError(
                f"ClassificationOp '{entry.id}' requires a 'query' reference"
            )
        query = refs[entry.query]
        if isinstance(entry.candidates, list):
            candidates = make_id(lowering.scope, "data", f"{entry.id}_candidates")
            lowering.queue(
                DataOpEntry(
                    id=candidates,
                    op=OpType.DATA,
                    data=entry.candidates,
                )
            )
        elif entry.candidates in refs:
            candidates = refs[entry.candidates]
        else:
            raise ValueError(
                f"ClassificationOp '{entry.id}' requires a 'candidates' reference"
            )
        return ClassificationOpEntry(
            id=internal,
            op=OpType.CLASSIFICATION,
            inputs=[query, candidates],
            query=query,
            candidates=candidates,
            config=entry.config,
        )
    if isinstance(entry, HttpFetchDoc):
        if entry.query not in refs:
            raise ValueError(
                f"HttpFetchOp '{entry.id}' requires a 'query' reference to an op or "
                "input"
            )
        query = refs[entry.query]
        return HttpFetchOpEntry(
            id=internal,
            op=OpType.HTTP_FETCH,
            inputs=[query],
            query=query,
            url=entry.url,
            method=entry.method,
            params=entry.params,
            body=entry.body,
            config=entry.config,
        )
    if isinstance(entry, FormatDoc):
        return FormatOpEntry(
            id=internal,
            op=OpType.FORMAT,
            inputs=input_ids,
            template=entry.template,
            format_paths=entry.format_paths,
            format_args=[refs[arg] for arg in entry.format_args],
            format_kwargs={
                key: refs[value] for key, value in entry.format_kwargs.items()
            },
        )
    if isinstance(entry, LambdaDoc):
        seed_read: NodeRead | None = None
        if isinstance(entry.seed, KeySeed):
            key_node = _seed_key_node(
                entry.id,
                entry.seed,
                entry.inputs,
                entry.mode,
                refs,
                lowering,
                OpType.LAMBDA,
            )
            seed_read = _queue_seed_entry(
                OpType.LAMBDA.value, entry.id, entry.seed, key_node, lowering
            )
        elif isinstance(entry.seed, NodeRead):
            raise ValueError(
                f"LambdaOp '{entry.id}' seed: key: Field required; a Lambda's seed"
                " derives each row's seed from its key"
            )
        # The document's own fields, set or not, become the entry's: only the
        # fields the user wrote are re-validated, so a policy the document
        # already accepted is not refused again for its mode.
        return LambdaOpEntry.model_validate(
            {
                **entry.model_dump(exclude_unset=True, exclude={"uses", "seed"}),
                "id": internal,
                "op": OpType.LAMBDA,
                "inputs": [*input_ids, seed_read.node] if seed_read else input_ids,
                "seed": seed_read,
                "clears_markers": entry.clears_markers,
            }
        )
    if isinstance(entry, LambdaOpEntry):
        return entry.model_copy(update={"id": internal, "inputs": input_ids})
    if isinstance(entry, JoinOpEntry):
        if not entry.inputs:
            raise ValueError(f"JoinOp '{entry.id}' requires at least one input")
        attach: dict[str, str] = {}
        for field, target in entry.attach.items():
            if target not in refs:
                raise ValueError(
                    f"JoinOp '{entry.id}' attach field {field!r} references unknown id "
                    f"{target!r}"
                )
            if target not in entry.inputs:
                raise ValueError(
                    f"JoinOp '{entry.id}' attach field {field!r} reads '{target}',"
                    " which is not listed in the op's inputs; add it there so its"
                    " producer is built before the join"
                )
            attach[field] = refs[target]
        return entry.model_copy(
            update={"id": internal, "inputs": input_ids, "attach": attach}
        )
    if isinstance(entry, ParseOpEntry):
        return entry.model_copy(update={"id": internal, "inputs": input_ids})
    raise ValueError(f"unsupported op type {entry.op!r}")


def _seed_key_node(
    entry_id: str,
    seed: KeySeed,
    inputs: list[str],
    mode: PythonMode,
    refs: Scoped,
    lowering: _Lowering,
    op_kind: OpType,
) -> str:
    """The internal id a key form's generated row function reads.

    The key column must be a known id and either listed in the op's inputs or a
    workflow input, which is always built, so its producer is built before the
    generated function that reads it. Only a mode that calls its function once
    per row takes a seed.
    """
    check_seed_mode(mode, f"{op_kind.value} '{entry_id}'")
    key_node = seed.key.node
    if key_node not in refs:
        raise ValueError(
            f"{op_kind.value} '{entry_id}' seed references unknown id '{key_node}'"
        )
    if key_node not in inputs and not isinstance(
        lowering.built(refs[key_node]), InputOpEntry
    ):
        raise ValueError(
            f"{op_kind.value} '{entry_id}' seed reads '{key_node}', which is not listed"
            " in the op's inputs; add it there so the seed's producer is built before"
            " it"
        )
    return refs[key_node]


def _queue_seed_entry(
    op_kind: str, entry_id: str, seed: KeySeed, key_node: str, lowering: _Lowering
) -> NodeRead:
    """Queue one key form's generated row function; the column its op reads."""
    template_id, round_number = _seed_identity(entry_id, lowering)
    generated = keyed_seed.seed_entry(
        entry_id,
        op_kind,
        seed,
        key_node,
        lowering.job_seed,
        round_number,
        lowering.scope,
        template_id,
    )
    if generated.id in lowering.graph_ops:
        raise ValueError(
            f"{op_kind} '{entry_id}' keyed seed generates the id '{generated.id}',"
            " which the graph already holds; rename that op so the generated row"
            " function has its own id"
        )
    lowering.queue(generated)
    return keyed_seed.seed_read(generated.id)


def _seed_identity(entry_id: str, lowering: _Lowering) -> tuple[str, int | None]:
    """The template id and round a key form hashes.

    An unrolled repeat copy draws as its body entry in its iteration. Every
    other op draws as itself in the workflow's round.
    """
    copy = lowering.copies.get(entry_id)
    return (entry_id, lowering.round_number) if copy is None else copy.draw_as


def _bind_rowwise_seed(
    entry: ChatDoc | CompletionDoc, refs: Scoped, lowering: _Lowering
) -> NodeRead | None:
    """A text op's per-row seed: a key form's generated node, or a column read."""
    seed = entry.rowwise_seed
    op_kind = OpType.COMPLETION if isinstance(entry, CompletionDoc) else OpType.CHAT
    if isinstance(seed, KeySeed):
        key_node = _seed_key_node(
            entry.id,
            seed,
            entry.inputs,
            PythonMode.ROW,
            refs,
            lowering,
            op_kind,
        )
        return _queue_seed_entry(op_kind.value, entry.id, seed, key_node, lowering)
    if seed is None:
        return None
    node_ref = seed.node
    if node_ref not in refs:
        raise ValueError(
            f"{op_kind.value} '{entry.id}' rowwise_seed reads '{node_ref}', which is"
            " not listed in the op's inputs; add it there so that its producer is"
            " built before this op"
        )
    if node_ref not in entry.inputs and not isinstance(
        lowering.built(refs[node_ref]), InputOpEntry
    ):
        raise ValueError(
            f"{op_kind.value} '{entry.id}' rowwise_seed reads '{node_ref}', which is"
            " not listed in the op's inputs; add it there so that its producer is"
            " built before this op"
        )
    return seed.model_copy(update={"node": refs[node_ref]})


def _bind_retrieval(spec: RetrievalSpec, entry_id: str, refs: Scoped) -> RetrievalSpec:
    """Point each param's user-facing node id at its internal op id."""
    params: list[RetrievalParam] = []
    for i, param in enumerate(spec.params):
        if param.node is None:
            params.append(param)
            continue
        if param.node not in refs:
            raise ValueError(
                f"DataRetrievalOp '{entry_id}' data_spec.params[{i}].node references "
                f"unknown input/op id '{param.node}'"
            )
        params.append(param.model_copy(update={"node": refs[param.node]}))
    return spec.model_copy(update={"params": params})


def _content_producer(
    content_ref: str, entry_id: str, refs: Scoped, lowering: _Lowering
) -> str:
    """The FormatOp a bare reference is read through, queued when it lacks one."""
    if content_ref not in refs:
        raise ValueError(
            f"op '{entry_id}' content references unknown id '{content_ref}'"
        )
    target = refs[content_ref]
    referenced = lowering.built(target)
    if isinstance(referenced, FormatOpEntry):
        return target
    fmt_id = make_id(lowering.scope, "format", entry_id)
    lowering.queue(
        FormatOpEntry(
            id=fmt_id,
            op=OpType.FORMAT,
            inputs=[target],
            template="{ref0}",
            format_kwargs={"ref0": target},
        )
    )
    return fmt_id


def _chat(entry: ChatDoc, refs: Scoped, lowering: _Lowering) -> ChatOpEntry:
    """A text chat entry, its message producer and column refs bound."""
    messages = _messages(entry, refs, lowering, "LLMChatOp")
    aggregate = _bind_table(entry.aggregate_table, refs)
    rowwise = _bind_table(entry.rowwise_columns, refs)
    fan_out = _sample_fan_out(entry, refs, rowwise or [], lowering)
    config = entry.config
    seed: NodeRead | None
    columns: ColumnTable | None
    if fan_out is not None:
        columns = list(fan_out.rowwise_columns)
        seed = fan_out.seed
        config = fan_out.config
    else:
        columns = rowwise
        seed = _bind_rowwise_seed(entry, refs, lowering)
    inputs = [messages]
    for table in (aggregate, columns):
        for column in table or []:
            if isinstance(column, NodeColumn) and column.node not in inputs:
                inputs.append(column.node)
    # A key form's generated row function feeds no message, so the graph
    # traversal would miss its producer; list it as an input.
    if seed is not None and seed.node not in inputs:
        inputs.append(seed.node)
    rowwise_messages = _bind_rowwise_messages(entry, refs)
    if (
        rowwise_messages is not None
        and rowwise_messages.node is not None
        and rowwise_messages.node not in inputs
    ):
        inputs.append(rowwise_messages.node)
    chat = ChatOpEntry(
        id=lowering.internal(entry.id),
        op=OpType.CHAT,
        inputs=inputs,
        messages=messages,
        config=config,
        cacheable=entry.cacheable,
        return_history=entry.return_history,
        structural_outputs=entry.structural_outputs,
        aggregate_table=aggregate,
        rowwise_template=entry.rowwise_template,
        rowwise_columns=columns,
        rowwise_messages=rowwise_messages,
        rowwise_seed=seed,
        system_messages=_system_messages(entry, entry.messages or []),
    )
    return chat


def _sample_fan_out(
    entry: ChatDoc, refs: Scoped, rowwise: ColumnTable, lowering: _Lowering
) -> keyed_seed.SampleFanOut | None:
    """Queue the per-sample fan-out a key-form chat with ``n > 1`` reads.

    A chat whose key form draws several samples per row gets an expand-mode
    step that turns each row into one row per sample; the chat reads its
    prompts and its seed from it and each request draws one sample.
    """
    seed = entry.rowwise_seed
    if not isinstance(seed, KeySeed):
        return None
    target = keyed_seed.key_target(seed, keyed_seed.CHAT_OP, entry.config)
    if target.samples <= 1:
        return None
    key_node = _seed_key_node(
        entry.id,
        seed,
        entry.inputs,
        PythonMode.ROW,
        refs,
        lowering,
        OpType.CHAT,
    )
    columns = keyed_seed.read_sample_columns(entry.id, rowwise)
    _check_sample_key_bound(entry, columns, key_node, lowering)
    template_id, round_number = _seed_identity(entry.id, lowering)
    fan_out = keyed_seed.fan_out_samples(
        keyed_seed.FanOut(
            op_id=entry.id,
            op_kind=keyed_seed.CHAT_OP,
            key_node=key_node,
            key_path=target.path,
            samples=target.samples,
            job_seed=lowering.job_seed,
            round_number=round_number,
            template_id=template_id,
            scope=lowering.scope,
            pairing=target.pairing,
        ),
        columns,
        key_node,
        entry.config,
    )
    if fan_out.entry.id in lowering.graph_ops:
        raise ValueError(
            f"LLMChatOp '{entry.id}' keyed seed generates the id"
            f" '{fan_out.entry.id}', which the graph already holds; rename that op so"
            " the generated fan-out has its own id"
        )
    lowering.queue(fan_out.entry)
    return fan_out


def _check_sample_key_bound(
    entry: ChatDoc,
    columns: list[NodeColumn],
    key_node: str,
    lowering: _Lowering,
) -> None:
    """Refuse a key-form chat whose columns bind no node the key is read from.

    The fan-out keys each sample by one of the columns' nodes, so the key's
    node must be among them; the refusal names the op rather than a bind
    failure.
    """
    if not any(column.node == key_node for column in columns):
        raise ValueError(
            f"LLMChatOp '{entry.id}' keyed seed reads"
            f" '{lowering.user_id(key_node)}'; no rowwise column binds it, so the"
            " fan-out cannot key each sample"
        )


def _vision(entry: VisionDoc, refs: Scoped, lowering: _Lowering) -> VisionOpEntry:
    """A vision chat entry, its message producer and image source bound."""
    messages = _messages(entry, refs, lowering, "LLMVisionOp")
    if entry.image_source not in refs:
        raise ValueError(
            f"LLMVisionOp '{entry.id}' image_source references unknown id "
            f"'{entry.image_source}'"
        )
    rowwise = _bind_table(entry.rowwise_columns, refs)
    return VisionOpEntry(
        id=lowering.internal(entry.id),
        op=OpType.VISION,
        inputs=[messages],
        messages=messages,
        config=entry.config,
        cacheable=entry.cacheable,
        return_history=entry.return_history,
        rowwise_template=entry.rowwise_template,
        rowwise_columns=rowwise,
        structural_outputs=entry.structural_outputs,
        system_messages=_system_messages(entry, entry.messages or []),
        image_source=refs[entry.image_source],
        image_path=entry.image_path,
    )


def _bind_table(table: ColumnTable | None, refs: Scoped) -> ColumnTable | None:
    """Each table column's user id pointed at its internal op id."""
    if table is None:
        return None
    resolved: ColumnTable = []
    for column in table:
        if isinstance(column, NodeColumn) and column.node in refs:
            column = column.model_copy(update={"node": refs[column.node]})
        resolved.append(column)
    return resolved


def _bind_rowwise_messages(entry: ChatDoc, refs: Scoped) -> RowwiseMessages | None:
    """The messages column, its node bound, refused when it reads an unlisted op."""
    column = entry.rowwise_messages
    if column is None:
        return None
    if column.node is None or column.node not in refs:
        raise ValueError(
            f"LLMChatOp '{entry.id}' rowwise_messages requires a known node"
        )
    if column.node not in entry.inputs:
        raise ValueError(
            f"LLMChatOp '{entry.id}' rowwise_messages reads '{column.node}', which is"
            " not listed in the op's inputs; add it there so its producer is built"
            " before the chat op"
        )
    return column.model_copy(update={"node": refs[column.node]})


def _system_messages(
    entry: ChatDoc | VisionDoc, messages: list[MessagePayload]
) -> list[str] | None:
    """The system messages: the field written, else the inline system contents."""
    if entry.system_messages is not None:
        return entry.system_messages
    if entry.rowwise_template is None or entry.messages is None:
        return None
    written = [message.content for message in messages if message.role == "system"]
    return written or None


def _messages(
    entry: ChatDoc | VisionDoc, refs: Scoped, lowering: _Lowering, op_kind: str
) -> str:
    """The MessageOp internal id a chat reads, queued for inline messages."""
    rowwise_messages = entry.rowwise_messages if isinstance(entry, ChatDoc) else None
    if rowwise_messages is not None and entry.messages_ref is None:
        if entry.messages is None:
            return _queue_empty_message(entry.id, lowering)
    if entry.messages_ref is not None:
        if entry.messages_ref not in refs:
            raise ValueError(
                f"{op_kind} '{entry.id}' messages_ref references unknown id "
                f"'{entry.messages_ref}'"
            )
        message_id = refs[entry.messages_ref]
        referenced = lowering.built(message_id)
        if not isinstance(referenced, MessageOpEntry):
            referenced_type = referenced.op if referenced is not None else "<pending>"
            raise ValueError(
                f"{op_kind} '{entry.id}' messages_ref '{entry.messages_ref}' must"
                f" reference a MessageOp, got '{referenced_type}'"
            )
        return message_id
    if entry.messages is not None:
        prepared, formats = _inline_messages(entry, refs, lowering)
        for fmt in formats:
            lowering.queue(fmt)
        return _queue_message(entry, prepared, formats, refs, lowering)
    raise ValueError(
        f"{op_kind} '{entry.id}' requires 'messages' (inline) or 'messages_ref'"
    )


def _queue_empty_message(entry_id: str, lowering: _Lowering) -> str:
    """The empty MessageOp a messages-column chat reads."""
    message_id = make_id(lowering.scope, "message", entry_id)
    lowering.queue(
        MessageOpEntry(id=message_id, op=OpType.MESSAGE, inputs=[], messages=[])
    )
    return message_id


def _queue_message(
    entry: ChatDoc | VisionDoc,
    prepared: list[MessagePayload],
    formats: list[FormatOpEntry],
    refs: Scoped,
    lowering: _Lowering,
) -> str:
    """The MessageOp an inline-messages chat reads."""
    seen: list[str] = []
    for ref in entry.inputs:
        dep = refs[ref]
        if dep not in seen:
            seen.append(dep)
    for fmt in formats:
        if fmt.id not in seen:
            seen.append(fmt.id)
    contents = {
        lowering.user_id_to_internal.get(message.content, message.content)
        for message in prepared
    }
    messages = [
        message.model_copy(
            update={
                "content": lowering.user_id_to_internal.get(
                    message.content, message.content
                )
            }
        )
        for message in prepared
    ]
    message_id = make_id(lowering.scope, "message", entry.id)
    lowering.queue(
        MessageOpEntry(
            id=message_id,
            op=OpType.MESSAGE,
            inputs=[dep for dep in seen if dep in contents],
            messages=messages,
        )
    )
    return message_id


def _inline_messages(
    entry: ChatDoc | VisionDoc, refs: Scoped, lowering: _Lowering
) -> tuple[list[MessagePayload], list[FormatOpEntry]]:
    """The inline messages prepared, and the FormatOps a prompt or bare ref adds."""
    messages = entry.messages or []
    if entry.prompt is not None:
        fmt_inputs: list[str] = []
        kwargs: dict[str, str] = {}
        for key, ref in entry.prompt.format_kwargs.items():
            if ref not in refs:
                raise ValueError(
                    f"LLMChat/Vision '{entry.id}' prompt.format_kwargs references "
                    f"unknown id '{ref}'"
                )
            internal = refs[ref]
            kwargs[key] = internal
            if internal not in fmt_inputs:
                fmt_inputs.append(internal)
        fmt_id = make_id(lowering.scope, "format", entry.id)
        fmt = FormatOpEntry(
            id=fmt_id,
            op=OpType.FORMAT,
            inputs=fmt_inputs,
            template=entry.prompt.template,
            format_kwargs=kwargs,
        )
        rewritten = [
            (
                message.model_copy(update={"content": fmt_id})
                if message.role == "user"
                else message
            )
            for message in messages
        ]
        return rewritten, [fmt]
    return _wrap_user_contents(messages, refs, lowering, entry.id)


def _wrap_user_contents(
    messages: list[MessagePayload], refs: Scoped, lowering: _Lowering, owner: str
) -> tuple[list[MessagePayload], list[FormatOpEntry]]:
    """Wrap a bare user-role reference through one ``{ref0}`` FormatOp."""
    fmt: FormatOpEntry | None = None
    prepared: list[MessagePayload] = []
    for message in messages:
        if message.role != "user":
            prepared.append(message)
            continue
        target = lowering.user_id_to_internal.get(message.content)
        if target is None:
            prepared.append(message)
            continue
        if isinstance(lowering.built(target), FormatOpEntry):
            prepared.append(message)
            continue
        if fmt is None:
            fmt_id = make_id(lowering.scope, "format", owner)
            fmt = FormatOpEntry(
                id=fmt_id,
                op=OpType.FORMAT,
                inputs=[target],
                template="{ref0}",
                format_kwargs={"ref0": target},
            )
        else:
            key = f"ref{len(fmt.format_kwargs)}"
            fmt = fmt.model_copy(
                update={
                    "format_kwargs": {**fmt.format_kwargs, key: target},
                    "inputs": fmt.inputs
                    + ([target] if target not in fmt.inputs else []),
                    "template": fmt.template + "{" + key + "}",
                }
            )
        prepared.append(message.model_copy(update={"content": fmt.id}))
    if fmt is None:
        return messages, []
    return prepared, [fmt]
