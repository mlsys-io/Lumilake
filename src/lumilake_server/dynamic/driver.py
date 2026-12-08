"""Validation and graph-assembly helpers for dynamic workflow rounds.

A round is a single job running the emitted subgraph. Without ``driver.api``
the round graph also holds an observation LambdaOp and a proposer LLMChatOp;
with it, the server computes the observation and calls the external planner.
"""

import ast
import json
import re
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    StrictStr,
    TypeAdapter,
    ValidationError,
    WrapValidator,
)

from lumilake_server import ops as ops_pkg
from lumilake_server import paths
from lumilake_server.common import retrieval_items_path
from lumilake_server.data_specs import (
    Column,
    ColumnTable,
    NodeColumn,
    NodeRead,
    PythonMode,
)
from lumilake_server.dynamic.blocks import (
    INPUT_NODE_ID,
    OBSERVATION_NODE_ID,
    PROPOSER_NODE_ID,
    fused_round_graph,
)
from lumilake_server.dynamic.library import LibraryEntry, _read_template
from lumilake_server.ops.data_ops import DataRetrievalOp
from lumilake_server.ops.entries import (
    SUPPORTED_OPS,
    DataOpEntry,
    FormatOpEntry,
    LambdaOpEntry,
    OpEntry,
    RetrievalOpEntry,
    op_id_prefix,
)
from lumilake_server.ops.join_ops import JoinOp
from lumilake_server.ops.llm_ops import LLMOp
from lumilake_server.ops.spec_validation import describe_errors
from lumilake_server.ops.util_ops import LambdaOp
from lumilake_server.parser.common import ParsedGraph, make_id
from lumilake_server.parser.constructs import (
    DocumentOp,
    DocumentOpKind,
    PromptSpec,
    RepeatOp,
    RouterOp,
    YamlChatOp,
    YamlVisionOp,
)
from lumilake_server.parser.routers import expand_routers
from lumilake_server.parser.yaml_parser import compile_entries
from lumilake_server.runtime.runtime_manager import (
    _coerce_output_value,
    _walk_output_path,
)
from lumilake_server.schemas.io import IOLocation, S3Location

_OBSERVATION_TEMPLATE_FILE = Path(__file__).with_name("observation_template.py.tpl")


def observation_lambda(*, preview_width: int = 900) -> str:
    """Load the observation LambdaOp source for ``preview_width`` chars.

    Reads the standalone ``observation_template.py.tpl`` and substitutes the
    preview character budget into its ``{width}`` placeholder.
    """
    source = _OBSERVATION_TEMPLATE_FILE.read_text()
    try:
        module = ast.parse(source)
    except SyntaxError as exc:
        raise DriverProtocolError(
            f"observation template is not valid Python: {exc}"
        ) from exc
    functions = [
        node
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "observe"
    ]
    if len(functions) != 1:
        raise DriverProtocolError(
            "observation template must define exactly one top-level observe function"
        )
    target = functions[0]
    start_line = target.lineno
    if target.decorator_list:
        start_line = min(decorator.lineno for decorator in target.decorator_list)
    lines = source.splitlines(keepends=True)
    function_source = "".join(lines[start_line - 1 : target.end_lineno])
    return function_source.replace("{width}", str(preview_width))


STOP = "STOP"
SUBGRAPH = "subgraph"

FIXED_ROUND_NODE_IDS: frozenset[str] = frozenset(
    {
        INPUT_NODE_ID,
        OBSERVATION_NODE_ID,
        PROPOSER_NODE_ID,
    }
)

_OP_CLASSES: dict[str, type] = {
    name: obj for name, obj in vars(ops_pkg).items() if isinstance(obj, type)
}
_MISSING_OP_CLASSES = SUPPORTED_OPS - _OP_CLASSES.keys()
if _MISSING_OP_CLASSES:
    raise RuntimeError(
        f"op types not exported by lumilake_server.ops: {sorted(_MISSING_OP_CLASSES)}"
    )
_OUTPUT_SOURCE_OPS: frozenset[str] = frozenset(
    name
    for name in SUPPORTED_OPS
    if issubclass(_OP_CLASSES[name], (LLMOp, DataRetrievalOp, LambdaOp, JoinOp))
)


class DriverProtocolError(Exception):
    """Raised when a job result or driver configuration violates the contract.

    Distinct from :class:`RuntimeError` so callers can distinguish a malformed
    plan/config from a job that legitimately failed.
    """


class LibraryRef(BaseModel):
    """A plan op that names a library template instead of listing its fields.

    It carries only what a reference may set: its own ``id``, the ``ref`` it
    names, and the ``inputs`` that wire the template's param slots. ``op`` may
    restate the template's type and is checked against it.
    """

    model_config = ConfigDict(extra="forbid")

    id: StrictStr
    ref: StrictStr
    inputs: list[StrictStr] = Field(default_factory=list)
    op: StrictStr | None = None


_PLAN_OP: TypeAdapter[DocumentOpKind] = TypeAdapter(DocumentOpKind)


def _route_plan_op(value: Any, _handler: Any) -> OpEntry | RouterOp | LibraryRef:
    """Validate a plan op as a library reference, or as a concrete entry."""
    if isinstance(value, (LibraryRef, OpEntry, RouterOp)):
        return value
    if isinstance(value, dict) and "ref" in value:
        return LibraryRef.model_validate(value)
    try:
        op = _PLAN_OP.validate_python(value)
    except ValidationError as exc:
        raise ValueError(_entry_error(value, exc)) from None
    if isinstance(op, RepeatOp):
        raise ValueError("a plan op may not be a RepeatOp")
    return op


type PlanOp = Annotated[
    SerializeAsAny[OpEntry | RouterOp] | LibraryRef, WrapValidator(_route_plan_op)
]
"""One plan op: a concrete typed entry, or a reference to a library template."""


def _entry_error(value: Any, exc: ValidationError) -> str:
    """A plan-op refusal, naming the op id and the field the planner wrote."""
    op_id = value.get("id") if isinstance(value, dict) else None
    if isinstance(op_id, str) and op_id:
        return f"subgraph op {op_id!r}: {describe_errors(exc)}"
    return f"plan op: {describe_errors(exc)}"


class SubgraphPlan(BaseModel):
    """Validated plan selecting the next round's subgraph."""

    model_config = ConfigDict(extra="forbid")

    ops: list[PlanOp]
    export: list[str] = []


class _RawPlan(BaseModel):
    """An untrusted plan dict, its ops already the typed plan union."""

    model_config = ConfigDict(extra="forbid")

    next: str
    ops: list[PlanOp] | None = None
    export: list[str] = []


class RoundBuild(BaseModel):
    """Typed result of assembling one round.

    The ``*_user_ids`` lists run parallel to the output-name lists so the route
    can key stored results by the id later rounds reference.
    """

    model_config = ConfigDict(extra="forbid")

    graph: ParsedGraph
    leaf_output_names: list[str]
    leaf_user_ids: list[str]
    export_output_names: list[str] = []
    export_user_ids: list[str] = []
    forwarded_inputs: dict[str, list[str]] = {}
    cleared_native_ids: list[str] = []


def round_output_location(
    base: IOLocation, run_namespace: str, round_index: int
) -> S3Location:
    """Derive a distinct output location for one round within a run.

    Folder outputs use fixed item names, so reusing one prefix would overwrite
    the previous round's export.
    """
    if not isinstance(base, S3Location):
        raise DriverProtocolError(f"unsupported output location type {base.type!r}")
    sep = "" if base.prefix.endswith("/") else "/"
    return base.model_copy(
        update={"prefix": f"{base.prefix}{sep}{run_namespace}/round-{round_index}/"}
    )


def validate_library(
    library: dict[str, dict[str, Any]] | None,
) -> dict[str, LibraryEntry]:
    """Read the reference library once at submit, refusing a bad template."""
    if not library:
        return {}
    templates: dict[str, LibraryEntry] = {}
    for ref, template in library.items():
        if not isinstance(template, dict):
            raise DriverProtocolError(f"library entry {ref!r} must be a mapping")
        try:
            templates[ref] = _read_template(template)
        except ValueError as exc:
            raise DriverProtocolError(f"library entry {ref!r}: {exc}") from None
    return templates


def resolve_subgraph(
    subgraph: Sequence[PlanOp],
    library: dict[str, LibraryEntry] | None,
) -> list[OpEntry | RouterOp]:
    """Render a round's plan ops into concrete typed entries.

    A concrete entry passes through. A library reference is rendered from its
    template: the template body with the reference's ``id`` and ``inputs``
    applied, then validated once into the op-entry union. The planner may not
    override the template's other config, which the reference model already
    refuses as an unknown key.
    """
    resolved: list[OpEntry | RouterOp] = []
    for op in subgraph:
        if not isinstance(op, LibraryRef):
            resolved.append(op)
            continue
        if not library or op.ref not in library:
            raise DriverProtocolError(
                f"subgraph op {op.id!r} references unknown library entry {op.ref!r}"
            )
        template = library[op.ref]
        if op.op is not None and template.template.op != op.op:
            raise DriverProtocolError(
                f"subgraph op {op.id!r} declares op {op.op!r} but library entry "
                f"{op.ref!r} is {template.template.op!r}"
            )
        try:
            resolved.append(template.render(op.ref, op.id, op.inputs))
        except ValueError as exc:
            raise DriverProtocolError(str(exc)) from None
    return resolved


def _entry_refs(entry: OpEntry) -> set[str]:
    """Every node id an entry's own fields name."""
    return _value_refs(
        entry.model_dump(exclude_unset=True, exclude={"id", "op", "inputs", "max_iter"})
    )


def _value_refs(value: Any) -> set[str]:
    """Every string a dumped field holds, through lists and mappings."""
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {ref for item in value for ref in _value_refs(item)}
    if isinstance(value, dict):
        return {ref for item in value.values() for ref in _value_refs(item)}
    return set()


def _concrete(ops: Sequence[OpEntry | RouterOp]) -> list[OpEntry]:
    """A validated subgraph's concrete entries; a router is expanded before it."""
    entries: list[OpEntry] = []
    for op in ops:
        if not isinstance(op, OpEntry):
            raise DriverProtocolError(
                f"subgraph op {op.id!r} is a router and was not expanded"
            )
        entries.append(op)
    return entries


def _default_forward_path(op_type: str, op: OpEntry) -> str:
    """The result path the runtime reads for an implicit reference to an op."""
    if op_type == "DataRetrievalOp" and isinstance(op, RetrievalOpEntry):
        return retrieval_items_path(op.data_spec.mode).as_dotted()
    return paths.WHOLE_OUTPUT.as_dotted()


def _dot(parts: Sequence[str | int]) -> paths.DotPath:
    """The dot path under ``items`` holding every walk part in order."""
    return paths.DotPath(*parts)


def _forward_values(
    items: list[dict[str, Any]], parts: Sequence[str | int], ref: str
) -> list[str]:
    """Walk each stored whole item with the runtime walker and coerce to strings."""
    return [_coerce_output_value(_walk_output_path(item, parts, ref)) for item in items]


def _forward_values_flattened(
    items: list[dict[str, Any]], parts: Sequence[str | int], ref: str
) -> list[str]:
    """Walk each stored whole item and flatten the result to one string per
    element (strings as-is, ``json.dumps`` otherwise)."""
    values: list[str] = []
    for item in items:
        walked = _walk_output_path(item, parts, ref)
        if isinstance(walked, list):
            values.extend(_coerce_output_value(v) for v in walked)
        else:
            values.append(_coerce_output_value(walked))
    return values


def _forward_values_per_row(
    items: list[dict[str, Any]],
    parts: Sequence[str | int],
    ref: str,
    consumer: str,
    rows: int,
) -> list[str]:
    """Walk each stored whole item to one string and align it with ``rows``.

    Each row is its own input slice, so the result must hold exactly one item
    per row; any other count is rejected rather than mis-aligned.
    """
    values: list[str] = []
    for index, item in enumerate(items):
        walked = _walk_output_path(item, parts, ref)
        if isinstance(walked, list):
            if len(walked) != 1:
                raise DriverProtocolError(
                    f"op {consumer!r} references {ref!r}: item {index} holds "
                    f"{len(walked)} values at {paths.ITEMS + _dot(parts)!r}, but a "
                    f"{rows}-row run binds exactly one value per row"
                )
            walked = walked[0]
        values.append(_coerce_output_value(walked))
    if len(values) != rows:
        raise DriverProtocolError(
            f"op {consumer!r} references {ref!r}: its result has "
            f"{len(values)} items for a {rows}-row run, so its items cannot "
            "be matched to rows"
        )
    return values


def _walk_values_per_row(
    items: list[dict[str, Any]],
    parts: Sequence[str | int],
    ref: str,
    consumer: str,
    rows: int,
) -> list[Any]:
    """Walk each stored whole item to its raw per-row value, uncoerced.

    Lets a caller tell a per-row scalar from a per-row list (a grouped
    reference) before deciding how to forward it.
    """
    values: list[Any] = []
    for index, item in enumerate(items):
        walked = _walk_output_path(item, parts, ref)
        if isinstance(walked, list) and len(walked) == 1:
            walked = walked[0]
        values.append(walked)
    values = _explode_one_list(values, rows)
    if len(values) != rows:
        raise DriverProtocolError(
            f"op {consumer!r} references {ref!r}: its result has "
            f"{len(values)} items for a {rows}-row run, so its items cannot "
            "be matched to rows"
        )
    return values


def _explode_one_list(values: list[Any], rows: int) -> list[Any]:
    """Split a single stored item holding the run's whole list into its rows."""
    if rows > 1 and len(values) == 1 and isinstance(values[0], list):
        return values[0]
    return values


def walk_archived_items(
    archived: dict[str, list[str]],
    configs: dict[str, OpEntry],
) -> dict[str, list[str]]:
    """Walk each archived whole item with its producer's default forward path.

    Leaf and export outputs archive the whole result item, so each is walked
    with the producer's default path and coerced to a string.
    """
    walked: dict[str, list[str]] = {}
    for node_id, values in archived.items():
        producer = configs.get(node_id)
        default_path = (
            paths.WHOLE_OUTPUT.as_dotted()
            if producer is None
            else _default_forward_path(producer.op, producer)
        )
        parts = paths.DotPath(default_path).relative_to(paths.ITEMS).parts
        items: list[dict[str, Any]] = []
        for value in values:
            try:
                items.append(json.loads(value))
            except (TypeError, ValueError) as exc:
                raise DriverProtocolError(
                    f"archived output for {node_id!r} is not a JSON item: " f"{value!r}"
                ) from exc
        walked[node_id] = _forward_values(items, parts, node_id)
    return walked


def forward_refs(
    subgraph: Sequence[DocumentOp],
    results: dict[str, list[dict[str, Any]]],
    configs: dict[str, OpEntry],
    rows: int = 1,
) -> tuple[list[DocumentOp], dict[str, list[str]]]:
    """Rewrite a round's subgraph so references to earlier-round ops bind as
    workflow inputs carrying exactly the value the in-graph reference would
    have read. With ``rows > 1`` every bound input holds exactly one value per row.
    """
    inputs: dict[str, list[str]] = {}
    ops: list[DocumentOp] = []
    materializers: list[OpEntry] = []
    materialized: set[str] = set()

    def bind_input(input_id: str, walked: list[Any]) -> None:
        inputs[input_id] = [_coerce_output_value(v) for v in walked]

    def add_materializer(ref: str, path: str, walked: list[Any]) -> str:
        """Bind a JSON input per row plus a pass-through LambdaOp; return its id."""
        input_id = f"{ref} | {path}"
        if input_id not in materialized:
            bind_input(input_id, walked)
            materializers.append(
                LambdaOpEntry(
                    id=f"{input_id} | rows",
                    op="LambdaOp",
                    inputs=[input_id],
                    fn_name="decode_rows",
                    code="def decode_rows(columns):\n    return columns[0]\n",
                    mode=PythonMode.ALIGNED,
                )
            )
            materialized.add(input_id)
        return f"{input_id} | rows"

    def bind_implicit(
        ref: str, consumer: str, *, image_source: bool = False
    ) -> str | None:
        """Bind an implicit reference; returns the rewritten ref (a materializer
        id) when the per-row value is a grouped list, else None to leave it
        unchanged."""
        if ref not in results:
            return None
        producer = configs[ref]
        default_path = _default_forward_path(producer.op, producer)
        parts = paths.DotPath(default_path).relative_to(paths.ITEMS).parts
        if rows > 1:
            walked = _walk_values_per_row(results[ref], parts, ref, consumer, rows)
            if any(isinstance(v, list) for v in walked):
                if not all(isinstance(v, list) for v in walked):
                    here = paths.ITEMS + _dot(parts)
                    raise DriverProtocolError(
                        f"op {consumer!r} references {ref!r}: some rows hold a list, "
                        f"some a scalar, at {here}; cannot be forwarded"
                    )
                if image_source:
                    raise DriverProtocolError(
                        f"op {consumer!r} image_source {ref!r} holds a list per row; "
                        "cannot be forwarded as JSON"
                    )
                return add_materializer(ref, default_path, walked)
            bind_input(ref, walked)
        else:
            walked = _forward_values(results[ref], parts, ref)
            bind_input(ref, walked)
        return None

    def bind_explicit(ref: str, path: str, consumer: str) -> tuple[str, str]:
        """Forward an explicit ``(node, path)`` reference, returning the
        ``(node, path)`` the consumer should read.

        A grouped reference binds a JSON input per row plus a materializer.
        """
        input_id = f"{ref} | {path}"
        if input_id in materialized:
            return f"{input_id} | rows", paths.WHOLE_OUTPUT.as_dotted()
        if input_id not in inputs:
            parts = paths.DotPath(path).relative_to(paths.ITEMS).parts
            if rows > 1:
                walked = _walk_values_per_row(results[ref], parts, ref, consumer, rows)
                if any(isinstance(v, list) for v in walked):
                    if not all(isinstance(v, list) for v in walked):
                        here = paths.ITEMS + _dot(parts)
                        raise DriverProtocolError(
                            f"op {consumer!r} references {ref!r}: some rows hold a "
                            f"list, some a scalar, at {here}; cannot be forwarded"
                        )
                    materializer = add_materializer(ref, path, walked)
                    return materializer, paths.WHOLE_OUTPUT.as_dotted()
                bind_input(input_id, walked)
            else:
                walked = _forward_values_flattened(results[ref], parts, ref)
                bind_input(input_id, walked)
        return input_id, ""

    for op in subgraph:
        rewritten = _forward_op(op, bind_implicit, bind_explicit, results, configs)
        ops.append(rewritten)
    ops.extend(materializers)
    return ops, inputs


def _forward_op(
    op: DocumentOp,
    bind_implicit: Callable[..., str | None],
    bind_explicit: Callable[[str, str, str], tuple[str, str]],
    results: dict[str, list[dict[str, Any]]],
    configs: dict[str, OpEntry],
) -> DocumentOp:
    """Rewrite one op's inputs, references and image source on a copy through
    the binders, reading its typed fields."""
    consumer = op.id
    update: dict[str, Any] = {
        "inputs": [bind_implicit(ref, consumer) or ref for ref in op.inputs]
    }
    if isinstance(op, YamlChatOp):
        if op.prompt is not None:
            update["prompt"] = _bind_prompt(op.prompt, consumer, bind_implicit)
        update["aggregate_table"] = _bind_table(
            op.aggregate_table, consumer, bind_explicit, results
        )
        update["rowwise_columns"] = _bind_table(
            op.rowwise_columns, consumer, bind_explicit, results
        )
        if op.rowwise_seed is not None:
            update["rowwise_seed"] = _bind_read(
                op.rowwise_seed, consumer, bind_explicit, results
            )
    elif isinstance(op, YamlVisionOp):
        if op.prompt is not None:
            update["prompt"] = _bind_prompt(op.prompt, consumer, bind_implicit)
        update["rowwise_columns"] = _bind_table(
            op.rowwise_columns, consumer, bind_explicit, results
        )
        bind_implicit(op.image_source, consumer, image_source=True)
    elif isinstance(op, FormatOpEntry):
        update["format_kwargs"] = {
            key: bind_implicit(ref, consumer) or ref
            for key, ref in op.format_kwargs.items()
        }
    elif isinstance(op, RetrievalOpEntry):
        params = [
            _bind_column(param, consumer, bind_explicit, results)
            for param in op.data_spec.params
        ]
        update["data_spec"] = op.data_spec.model_copy(update={"params": params})
    return op.model_copy(update=update)


def _bind_prompt(
    prompt: PromptSpec, consumer: str, bind_implicit: Callable[..., str | None]
) -> PromptSpec:
    """A prompt template whose format kwargs are forwarded."""
    return prompt.model_copy(
        update={
            "format_kwargs": {
                key: bind_implicit(ref, consumer) or ref
                for key, ref in prompt.format_kwargs.items()
            }
        }
    )


def _bind_table(
    table: ColumnTable | None,
    consumer: str,
    bind_explicit: Callable[[str, str, str], tuple[str, str]],
    results: dict[str, list[dict[str, Any]]],
) -> ColumnTable | None:
    if table is None:
        return None
    return [
        (
            _bind_column(column, consumer, bind_explicit, results)
            if isinstance(column, NodeColumn)
            else column
        )
        for column in table
    ]


def _bind_column[ColT: Column](
    column: ColT,
    consumer: str,
    bind_explicit: Callable[[str, str, str], tuple[str, str]],
    results: dict[str, list[dict[str, Any]]],
) -> ColT:
    """Forward one column read, when its node is an earlier result and it names
    a path."""
    if not column.path or column.node is None or column.node not in results:
        return column
    node, path = bind_explicit(column.node, column.path, consumer)
    return column.model_copy(update={"node": node, "path": path})


def _bind_read[ReadT: NodeRead](
    read: ReadT,
    consumer: str,
    bind_explicit: Callable[[str, str, str], tuple[str, str]],
    results: dict[str, list[dict[str, Any]]],
) -> ReadT:
    """Forward one ``(node, path)`` read, when its node is an earlier result and
    it names a path; a read with no path takes the whole output, which the
    producer's own input literal carries."""
    if not read.path or read.node not in results:
        return read
    node, path = bind_explicit(read.node, read.path, consumer)
    return read.model_copy(update={"node": node, "path": path})


def _validate_declared_inputs(
    op: OpEntry,
    available_ops: dict[str, OpEntry],
) -> None:
    """Reject a mismatch between declared inputs and the native dependency set.

    The parser is the source of truth for what an op consumes. We build the op
    through the same compile ``build_round`` uses, then compare the declared
    ``inputs`` set against the parser-derived native dependency set in BOTH
    directions: a declared input the native config does not consume is rejected,
    and a native reference missing from declared inputs is rejected. If the op
    config references an undeclared node, the parser raises ``unknown id``, which
    we surface as a native-but-undeclared rejection.
    """
    op_id, op_type = op.id, op.op
    declared = {ref for ref in op.inputs if ref != INPUT_NODE_ID}
    probe_ops: list[OpEntry] = []
    seen: set[str] = set()

    def add_probe(ref: str) -> None:
        if ref == INPUT_NODE_ID or ref == op_id or ref in seen:
            return
        seen.add(ref)
        real = available_ops.get(ref)
        if real is None:
            probe_ops.append(DataOpEntry(id=ref, op="DataOp", data=["x"]))
            return
        probe_op = real.model_copy(
            update={"inputs": [dep for dep in real.inputs if dep != op_id]}
        )
        probe_ops.append(probe_op)
        for dep in probe_op.inputs:
            add_probe(dep)

    for ref in declared:
        add_probe(ref)
    try:
        parsed = compile_entries([op, *probe_ops], {INPUT_NODE_ID: []}, "depcheck")
    except ValueError as exc:
        raise DriverProtocolError(
            f"subgraph op {op_id!r} references a node not in its declared "
            f"inputs: {exc}"
        ) from exc
    graph_name = "depcheck"
    native = parsed.ops
    internal_to_user: dict[str, str] = {}
    for probe_op in [op, *probe_ops]:
        internal_to_user[_internal_id(graph_name, probe_op.op, probe_op.id)] = (
            probe_op.id
        )

    native_op = native.get(_internal_id(graph_name, op_type, op_id))
    if native_op is None:
        raise DriverProtocolError(
            f"subgraph op {op_id!r} did not produce a native node"
        )

    def resolve_to_user(internal: str) -> set[str]:
        user = internal_to_user.get(internal)
        if user is not None:
            return {user}
        implicit = native.get(internal)
        if implicit is None:
            return set()
        resolved: set[str] = set()
        for dep in implicit.inputs:
            resolved.update(resolve_to_user(dep))
        return resolved

    config_refs = _entry_refs(native_op)
    if op_type == "JoinOp":
        # A join consumes every input it declares.
        config_refs.update(native_op.inputs)
    if not any(internal in native for internal in config_refs):
        return
    native_deps: set[str] = set()
    for internal in config_refs:
        native_deps.update(resolve_to_user(internal))
    native_deps.discard(INPUT_NODE_ID)

    for ref in declared:
        if ref not in native_deps:
            raise DriverProtocolError(
                f"subgraph op {op_id!r} declares input {ref!r} but its "
                f"{op_type} config does not reference it"
            )
    for ref in native_deps:
        if ref not in declared:
            raise DriverProtocolError(
                f"subgraph op {op_id!r} config references {ref!r} but it is "
                f"missing from the declared inputs"
            )


def validate_emitted_subgraph(
    subgraph: Sequence[OpEntry | RouterOp],
    node_registry: dict[str, OpEntry],
    max_nodes: int,
    library: dict[str, LibraryEntry] | None = None,
    *,
    export: list[str] | None = None,
    results: dict[str, list[dict[str, Any]]] | None = None,
) -> list[OpEntry]:
    """Structurally validate a planner-emitted subgraph, returning it rendered.

    A router is dropped here: the caller expands it on the typed ops first, and
    only its branches reach the graph. A reference to an earlier op without an
    available result is rejected rather than recomputed.
    """
    if len(subgraph) > max_nodes:
        raise DriverProtocolError(
            f"subgraph exceeds max_nodes_per_round={max_nodes}: got {len(subgraph)}"
        )
    if not subgraph:
        raise DriverProtocolError("subgraph must not be empty")

    resolved = _concrete(resolve_subgraph(subgraph, library))

    ids: set[str] = set()
    types: dict[str, str] = {}
    available_ops: dict[str, OpEntry] = {op.id: op for op in resolved}
    available_ops.update(node_registry)
    for op in resolved:
        op_id = op.id
        if op_id in FIXED_ROUND_NODE_IDS:
            raise DriverProtocolError(
                f"subgraph op id {op_id!r} is reserved for the fused round graph"
            )
        if op_id in node_registry:
            raise DriverProtocolError(
                f"subgraph op id {op_id!r} collides with an existing node; "
                "nodes are immutable once created"
            )
        if op_id in ids:
            raise DriverProtocolError(f"duplicate subgraph op id {op_id!r}")
        ids.add(op_id)
        if op.op not in SUPPORTED_OPS:
            raise DriverProtocolError(
                f"subgraph op {op_id!r} has unsupported op type {op.op!r}; "
                f"supported: {sorted(SUPPORTED_OPS)}"
            )
        types[op_id] = op.op
        _validate_declared_inputs(op, available_ops)

    if export is not None:
        for exported_id in export:
            if exported_id not in ids:
                raise DriverProtocolError(
                    f"exported op id {exported_id!r} is not an op of this subgraph"
                )

    available_results = set(results) if results is not None else None
    seen: set[str] = set()
    for op in resolved:
        op_id = op.id
        for ref in op.inputs:
            if ref == INPUT_NODE_ID:
                continue
            if ref in node_registry:
                if available_results is not None and ref not in available_results:
                    raise DriverProtocolError(
                        f"subgraph op {op_id!r} references earlier op {ref!r}, "
                        "whose result is not available (it was neither a leaf "
                        "nor exported); no recompute is allowed"
                    )
                continue
            if ref not in ids:
                raise DriverProtocolError(
                    f"subgraph op {op_id!r} references unknown node id {ref!r}"
                )
            if ref not in seen:
                raise DriverProtocolError(
                    f"subgraph op {op_id!r} references {ref!r} which is not "
                    "emitted before it; subgraph must be acyclic"
                )
        seen.add(op_id)

    consumed: set[str] = set()
    for op in resolved:
        consumed.update(op.inputs)
    for op in resolved:
        if op.id in consumed:
            continue
        if types[op.id] not in _OUTPUT_SOURCE_OPS:
            raise DriverProtocolError(
                f"subgraph leaf {op.id!r} is a {types[op.id]}, which cannot be"
                " archived; every leaf must be an LLMOp, DataRetrievalOp, LambdaOp or"
                " JoinOp"
            )
    return resolved


_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _strip_plan_wrappers(value: str) -> str:
    """Strip a reasoning model's wrappers from around the plan JSON.

    A reasoning model emits its chain of thought in a ``<think>`` block and
    often fences the answer; both wrap the plan without changing it.
    """
    stripped = _THINK_BLOCK_RE.sub("", value)
    fenced = _FENCE_RE.match(stripped)
    return fenced.group(1) if fenced else stripped.strip()


def system_message(
    goal: str,
    observations: list[str],
    topology: list[str],
    threshold: float | None = None,
    library: dict[str, LibraryEntry] | None = None,
) -> str:
    """Render the proposer system message: goal + prior observations + topology."""
    lines = [
        "You are the planner for a dynamic analysis workflow. Each round you "
        "emit a small acyclic subgraph of ops that advances the goal, or STOP "
        "when the accumulated evidence is sufficient.",
        "",
        f"GOAL: {goal}",
    ]
    if observations:
        lines.append("")
        lines.append("PRIOR OBSERVATIONS:")
        for index, observation in enumerate(observations):
            lines.append(f"--- observation {index} ---")
            lines.append(observation)
    lines.append("")
    lines.append("AVAILABLE NODES (existing, immutable, reference by id):")
    lines.append(", ".join([INPUT_NODE_ID, *topology]))
    lines.append(
        f"{INPUT_NODE_ID} is the run's input node, carrying the symbol under "
        "analysis; wire it to any op that needs the symbol."
    )
    lines.append(
        'Every "id" you emit must be NEW and must not be any id already '
        "listed in AVAILABLE NODES. To use an existing node, name it in "
        '"inputs" only — never declare it again as an op. For example, if '
        "top_sector_1 already exists, the correct plan is a single op "
        '{"id": "peers_in_sector_1", "ref": "peers_in_sector", '
        '"inputs": ["top_sector_1"]} — not one that also declares '
        "top_sector_1 again."
    )
    lines.append("")
    lines.append(
        'Emit a structured plan: either {"next": "STOP"} or '
        '{"next": "subgraph", "ops": [...]} where each op is '
        '{"id": <unique id>, "op": <op type>, "inputs": [<node ids>], '
        "...fields}. Each op's inputs must reference an existing node id or "
        "another op id in the same subgraph, and the subgraph must be acyclic. "
        "Available op types: " + ", ".join(sorted(SUPPORTED_OPS)) + "."
    )
    if library:
        lines.append("")
        lines.append("REFERENCE LIBRARY (pre-configured op templates):")
        for ref, template in library.items():
            lines.append(f"- {ref}: {template.template.op}")
            for key, value in template.template.model_dump(
                exclude_unset=True, exclude={"id", "op", "inputs"}
            ).items():
                rendered = str(value).replace("\n", " ")
                lines.append(f"    {key}: {rendered[:200]}")
            lines.append(
                f'    To use it, emit {{"id": <unique id>, "ref": "{ref}", '
                '"inputs": [<node ids>]} — key "ref", never "op"; the '
                "template fills in the rest."
            )
            if template.param_bindings:
                lines.append(
                    "    Its inputs wire its declared param slots in order; "
                    "the template config is otherwise immutable."
                )
    if threshold is not None:
        lines.append("")
        lines.append(
            f"Stop when the observed evidence meets this sufficiency threshold: "
            f"{threshold}."
        )
    return "\n".join(lines)


def planner_messages(
    *,
    goal: str,
    observations: list[str],
    topology: list[str],
    threshold: float | None,
    library: dict[str, LibraryEntry] | None,
    has_subgraph: bool,
    round_observation: str | None = None,
) -> tuple[str, str]:
    """Render the planner system and user messages.

    The user message asks for the first subgraph or the next one based on the
    last round's observation, followed by ``round_observation`` when given.
    """
    system = system_message(goal, observations, topology, threshold, library)
    user = (
        "Emit the first subgraph that starts to advance the goal."
        if not has_subgraph
        else "Here is the observation from the last round. Based on it, emit "
        "the next subgraph, or STOP."
    )
    if round_observation is not None:
        user = f"{user}\n\n{round_observation}"
    return system, user


def compute_observation(leaf_outputs: dict[str, list[str]], preview_width: int) -> str:
    """Compute the round observation string from the archived leaf outputs."""
    source = observation_lambda(preview_width=preview_width)
    namespace: dict[str, Any] = {"json": json}
    exec(source, namespace)
    observe = namespace["observe"]
    per_leaf: list[Any] = [leaf_outputs[leaf_id] for leaf_id in sorted(leaf_outputs)]
    return observe(per_leaf)


def result_outputs(result: Any) -> dict[str, Any]:
    """Extract and validate the nested outputs envelope from a job result."""
    if not isinstance(result, dict):
        raise DriverProtocolError(
            f"job result envelope must be a dict, got {type(result).__name__}"
        )
    nested = result.get("result")
    if not isinstance(nested, dict):
        raise DriverProtocolError(
            "job result envelope must contain a dict 'result' field"
        )
    outputs = nested.get("outputs")
    if not isinstance(outputs, dict):
        raise DriverProtocolError(
            "job result 'result' field must contain a dict 'outputs' field"
        )
    return outputs


def validate_plan(raw_outputs: dict[str, Any]) -> SubgraphPlan | None:
    """Parse and validate the proposer's plan from a job result.

    Requires exactly one ``plan`` output carrying one serialized value.
    """
    plan_outputs: list[Any] = []
    for graph_outputs in raw_outputs.values():
        if not isinstance(graph_outputs, dict):
            raise DriverProtocolError(
                "malformed graph outputs: expected dict, got "
                f"{type(graph_outputs).__name__}"
            )
        if "plan" in graph_outputs:
            plan_outputs.append(graph_outputs["plan"])
    if not plan_outputs:
        raise DriverProtocolError("job result has no 'plan' output")
    if len(plan_outputs) != 1:
        raise DriverProtocolError(
            f"expected exactly one 'plan' output across the result, "
            f"got {len(plan_outputs)}"
        )
    plan_values = plan_outputs[0]
    if not isinstance(plan_values, list):
        raise DriverProtocolError(
            f"'plan' output must be a list, got {type(plan_values).__name__}"
        )
    if len(plan_values) != 1:
        raise DriverProtocolError(
            f"expected exactly one plan value, got {len(plan_values)}"
        )
    value = plan_values[0]
    if not isinstance(value, str):
        raise DriverProtocolError(
            f"plan value must be a serialized string, got {type(value).__name__}"
        )
    return validate_plan_text(value)


def validate_plan_text(value: str) -> SubgraphPlan | None:
    """Parse and validate one serialized plan string.

    ``next`` must be drawn from ``{STOP, SUBGRAPH}``; anything malformed raises
    :class:`DriverProtocolError`. A ``STOP`` plan returns ``None``.
    """
    try:
        plan = json.loads(_strip_plan_wrappers(value))
    except (ValueError, TypeError) as exc:
        raise DriverProtocolError(f"plan is not valid JSON: {exc}") from exc
    if not isinstance(plan, dict):
        raise DriverProtocolError(
            f"plan must decode to an object, got {type(plan).__name__}"
        )
    try:
        raw = _RawPlan.model_validate(plan)
    except ValidationError as exc:
        raise DriverProtocolError(f"malformed plan: {describe_errors(exc)}") from exc

    if raw.next == STOP:
        if raw.ops:
            raise DriverProtocolError("STOP plan must not include ops")
        return None
    if raw.next == SUBGRAPH:
        if raw.ops is None:
            raise DriverProtocolError("subgraph plan requires an 'ops' list")
        return SubgraphPlan(ops=raw.ops, export=raw.export)
    raise DriverProtocolError(
        f"plan 'next' must be one of {sorted([STOP, SUBGRAPH])}, got {raw.next!r}"
    )


def plan_to_dict(plan: SubgraphPlan | None) -> dict[str, Any]:
    """Render a validated plan back to a plain dict; ``None`` renders as STOP."""
    if plan is None:
        return {"next": STOP}
    return {
        "next": SUBGRAPH,
        "ops": [op.model_dump(exclude_unset=True) for op in plan.ops],
        "export": plan.export,
    }


def _current_leaves(subgraph: Sequence[OpEntry]) -> list[str]:
    """Return the ids of current-subgraph nodes no other current node consumes."""
    consumed: set[str] = set()
    for op in subgraph:
        consumed.update(op.inputs)
    return [op.id for op in subgraph if op.id not in consumed]


def build_round(
    subgraph: Sequence[PlanOp],
    *,
    node_registry: dict[str, OpEntry],
    round_index: int,
    goal: str,
    observations: list[str],
    topology: list[str],
    preview_width: int,
    model: str,
    max_tokens: int,
    temperature: float,
    threshold: float | None = None,
    library: dict[str, LibraryEntry] | None = None,
    results: dict[str, list[dict[str, Any]]] | None = None,
    export: Sequence[str] = (),
    chat_template_kwargs: dict[str, Any] | None = None,
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    dtype: str | None = None,
    extra_engine_kwargs: dict[str, Any] | None = None,
    include_proposer: bool = True,
    rows: int = 1,
    cleared_ids: Collection[str] = (),
) -> RoundBuild:
    """Assemble the native graph for one round.

    References to earlier-round ops are forwarded as workflow inputs from
    ``results``, so no earlier op is pulled back into this round's graph.
    """
    expanded, cleared = expand_routers(resolve_subgraph(subgraph, library))
    cleared = cleared | frozenset(cleared_ids)
    resolved = _concrete(expanded)
    forwarded, inputs = forward_refs(
        resolved, results if results is not None else {}, node_registry, rows
    )
    workflow_inputs: dict[str, list[str]] = {INPUT_NODE_ID: []}
    workflow_inputs.update(inputs)
    graph_name = f"round_{round_index}"
    parsed = compile_entries(forwarded, workflow_inputs, graph_name)
    leaves = _current_leaves(resolved)
    leaf_pairs = sorted(
        (_internal_id(graph_name, op.op, op.id), op.id)
        for op in resolved
        if op.id in leaves
    )
    leaf_ids = [internal for internal, _ in leaf_pairs]
    leaf_user_ids = [user for _, user in leaf_pairs]
    export_pairs = sorted(
        (_internal_id(graph_name, op.op, op.id), op.id)
        for op in resolved
        if op.id in export and op.id not in leaves
    )
    export_ids = [internal for internal, _ in export_pairs]
    export_user_ids = [user for _, user in export_pairs]
    cleared_native_ids = [
        _internal_id(graph_name, "LambdaOp", user_id) for user_id in sorted(cleared)
    ]
    system, user = planner_messages(
        goal=goal,
        observations=observations,
        topology=topology,
        threshold=threshold,
        library=library,
        has_subgraph=bool(resolved),
    )
    graph = fused_round_graph(
        parsed,
        leaf_ids=leaf_ids,
        export_ids=export_ids,
        proposer_system=system,
        proposer_user=user,
        lambda_code=observation_lambda(preview_width=preview_width),
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        chat_template_kwargs=chat_template_kwargs,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        dtype=dtype,
        extra_engine_kwargs=extra_engine_kwargs,
        include_proposer=include_proposer,
    )
    return RoundBuild(
        graph=graph,
        leaf_output_names=[f"leaf_{leaf_id}" for leaf_id in leaf_ids],
        leaf_user_ids=leaf_user_ids,
        export_output_names=[f"export_{export_id}" for export_id in export_ids],
        export_user_ids=export_user_ids,
        forwarded_inputs=inputs,
        cleared_native_ids=cleared_native_ids,
    )


def _internal_id(scope: str, op_type: str, user_id: str) -> str:
    """Derive the native op id the YAML parser assigns for ``(scope, op, id)``."""
    return make_id(scope, op_id_prefix(op_type), user_id)
