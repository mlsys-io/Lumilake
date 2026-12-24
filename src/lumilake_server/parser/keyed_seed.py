"""Deriving a per-row seed from a row key through generated python steps.

A key form on a Lambda's ``seed`` or a chat's ``rowwise_seed`` becomes a
generated row-mode ``LambdaOp`` that returns each row's seed, and the reader
reads that node's whole output. A key-form chat that draws several samples per
row (``config.n`` above one) instead gets an expand-mode ``LambdaOp`` that fans
each row out into one row per sample, each carrying that row's column values
and that sample's ``[key, sample]`` seed, and the chat reads its prompts and
its seed back from it, one request per item.

Both generated functions are programs in ``runtime/scripts`` rendered with the
op's own values, so the draw is the PRF :func:`keyed_seed` computes: the first
8 bytes of SHA-256 over ``[job seed, op id, round, key]`` as canonical JSON,
reduced mod 2^31. A sample's key is ``[key, j]``, so sample j of key k draws
``PRF(seed, op id, round, [k, j])`` and raising n leaves the earlier samples'
draws unchanged.

The YAML lowering queues the generated entry where it lowers the reader; a
native graph, which is validated entry by entry and never lowered, is
rewritten here first so its key form reaches the same typed reader.
"""

from dataclasses import dataclass
from typing import Any

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    TypeAdapter,
    ValidationError,
)

from lumilake_server import paths
from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import (
    ColumnTable,
    KeySeed,
    NodeColumn,
    NodeRead,
    Pairing,
    PythonMode,
    SeedForm,
)
from lumilake_server.ops.entries import LambdaOpEntry, OpType
from lumilake_server.ops.spec_validation import describe_errors
from lumilake_server.parser.common import make_id
from lumilake_server.runtime.scripts.render import program, render
from lumilake_server.runtime.scripts.seed_helpers import seed_prf

SEED_PREFIX = "seed"
"""The id prefix of a key form's generated row function; no op type has it."""
SAMPLE_PREFIX = "sample"
"""The id prefix of a key form's generated fan-out; no op type has it."""
NATIVE_SCOPE = "native"
"""The scope a native graph's generated row function id derives from."""
SEED_FN_NAME = "seed_for_row"
SAMPLE_FN_NAME = "samples_for_row"
SAMPLE_SEED_LABEL = "__seed"
"""The key the fan-out writes each row's sample seed to."""
SEED_MODULUS = 2**31

LAMBDA_OP = "LambdaOp"
CHAT_OP = "LLMChatOp"
COMPLETION_OP = "LLMCompletionOp"
SEED_FIELDS = {
    LAMBDA_OP: "seed",
    CHAT_OP: "rowwise_seed",
    COMPLETION_OP: "rowwise_seed",
}
"""The op kinds a key form fits, and the field each carries it in."""

_NATIVE_CONFIG: TypeAdapter[GenerationConfig] = TypeAdapter(GenerationConfig)
"""A native chat's config, read with the field path a refusal names."""


def keyed_seed(
    job_seed: int, template_id: str, round_number: int | None, key: Any
) -> int:
    """The seed the generated row function draws for one ``(op, round, key)``."""
    return seed_prf(job_seed, template_id, round_number, key, SEED_MODULUS)


def key_parts(path: str) -> list[str | int]:
    """The field names a key path drills below ``items``."""
    if not path:
        return []
    dotted = paths.DotPath(path)
    if not dotted.is_relative_to(paths.ITEMS):
        raise ValueError(f"key path must start with 'items.', got '{path}'")
    parts = list(dotted.relative_to(paths.ITEMS).parts)
    if parts[:1] == [paths.WHOLE_OUTPUT.name]:
        parts = parts[1:]
    return parts


def seed_op_id(op_id: str, scope: str) -> str:
    """The id of the row function generated for one op, held by no user op."""
    return make_id(scope, SEED_PREFIX, op_id)


def sample_op_id(op_id: str, scope: str) -> str:
    """The id of the fan-out generated for one op, held by no user op."""
    return make_id(scope, SAMPLE_PREFIX, op_id)


def read_sample_columns(op_id: str, columns: ColumnTable | None) -> list[NodeColumn]:
    """The fan-out's node columns, refusing a literal column or the seed label."""
    if not columns:
        raise ValueError(f"LLMChatOp '{op_id}' config.n > 1 needs rowwise_columns")
    node_columns = [column for column in columns if isinstance(column, NodeColumn)]
    if len(node_columns) != len(columns):
        literal = next(
            index for index, column in enumerate(columns) if column not in node_columns
        )
        raise ValueError(
            f"LLMChatOp '{op_id}' config.n > 1 needs node columns;"
            f" rowwise_columns[{literal}]: a literal column has no rows to fan out"
        )
    for column in node_columns:
        if column.label == SAMPLE_SEED_LABEL:
            raise ValueError(
                f"LLMChatOp '{op_id}' config.n > 1 labels a rowwise column"
                f" '{SAMPLE_SEED_LABEL}', which the fan-out writes its sample seed to;"
                " rename that column"
            )
    return node_columns


NO_KEY: str = "{named} has no row key in the value with path {columns}: %s"
"""The runtime refusal for a row whose key path finds nothing, with its row."""
NULL_KEY: str = "{named} has a null row key in {columns}: %s"
"""The runtime refusal for a row whose key is null, with its row."""
NO_CELL: str = "{where} has no value for {label!r}: %s"
"""The runtime refusal for a cell the fan-out cannot read, with its row."""
NO_ROW_KEY: str = "{where} has no row key at {key_at}: %s"
"""The runtime refusal for a row the fan-out cannot key, with its row."""
NULL_ROW_KEY: str = "{where} has a null row key at {key_at}: %s"
"""The runtime refusal for a row whose fan-out key is null, with its row."""
REPEATED_KEY: str = (
    "{named} derives one seed per key, but rows %r and %r of this task"
    " share a key; declare pairing: shared if the same key should draw the same seed"
)
"""The runtime refusal for a repeated key inside one task."""


def escaped(message: str) -> str:
    """One message with its literal ``%`` escaped for the task's ``%`` splice."""
    return message.replace("%", "%%")


def seed_source(
    job_seed: int,
    template_id: str,
    round_number: int | None,
    parts: list[str | int],
    op_kind: str,
    shared: bool,
) -> str:
    """The source of a keyed-seed row function, which returns one row's seed."""
    named = escaped(f"{op_kind} '{template_id}'")
    columns = escaped(paths.DotPath(*parts).as_dotted() or "<the value itself>")
    return render(
        program("seed_task"),
        {
            "__PARTS__": parts,
            "__MISSING__": NO_KEY.format(named=named, columns=columns),
            "__NULL__": NULL_KEY.format(named=named, columns=columns),
            "__DUPLICATE__": REPEATED_KEY.format(named=named),
            "__UNIQUE__": not shared,
            "__JOB_SEED__": job_seed,
            "__TEMPLATE_ID__": template_id,
            "__ROUND__": round_number,
            "__MODULUS__": SEED_MODULUS,
        },
    )


@dataclass(frozen=True)
class KeyTarget:
    """Where a key form reads each row's key, how it pairs, and its samples."""

    node: str
    path: str
    pairing: Pairing
    samples: int


def key_target(
    spec: KeySeed, op_kind: str, config: GenerationConfig | None
) -> KeyTarget:
    """The key form's column, pairing and samples per row, checked for this op."""
    column = spec.key
    samples = 1
    if op_kind == CHAT_OP and config is not None and config.n is not None:
        samples = config.n
    return KeyTarget(column.node, column.path, spec.pairing, samples)


def seed_entry(
    op_id: str,
    op_kind: str,
    spec: KeySeed,
    key_node: str,
    job_seed: int,
    round_number: int | None,
    scope: str,
    template_id: str | None = None,
) -> LambdaOpEntry:
    """The row-mode ``LambdaOp`` entry that returns each row's seed from its key.

    ``template_id`` is the id the generated function hashes when it differs
    from the reader's own, as an unrolled repeat copy's does.
    """
    return LambdaOpEntry(
        id=seed_op_id(op_id, scope),
        op=OpType.LAMBDA,
        inputs=[key_node],
        fn_name=SEED_FN_NAME,
        code=seed_source(
            job_seed,
            op_id if template_id is None else template_id,
            round_number,
            key_parts(spec.key.path),
            op_kind,
            spec.pairing is Pairing.SHARED,
        ),
        mode=PythonMode.ROW,
    )


def seed_read(seed_id: str) -> NodeRead:
    """The column a reader binds: the generated node's whole output."""
    return NodeRead(node=seed_id, path=paths.WHOLE_OUTPUT.as_dotted())


@dataclass(frozen=True)
class FanOut:
    """The key, sample count and op identity one fan-out is built for."""

    op_id: str
    op_kind: str
    key_node: str
    key_path: str
    samples: int
    job_seed: int
    round_number: int | None
    template_id: str
    scope: str
    pairing: Pairing


@dataclass
class SampleFanOut:
    """A fan-out entry and the chat op it rewires, for the lowering to queue."""

    entry: LambdaOpEntry
    rowwise_columns: list[NodeColumn]
    seed: NodeRead
    config: GenerationConfig


def sample_source(
    columns: list[tuple[str, int, list[str | int]]],
    key_slot: int,
    key_path: str,
    samples: int,
    job_seed: int,
    template_id: str,
    round_number: int | None,
    shared: bool,
    where: str,
) -> str:
    """The source of a fan-out function: one row becomes one row per sample."""
    parts = key_parts(key_path)
    where = escaped(where)
    key_at = escaped(paths.DotPath(*parts).as_dotted() or "<the value itself>")
    return render(
        program("sample_task"),
        {
            "__COLUMNS__": [
                (
                    label,
                    slot,
                    path,
                    NO_CELL.format(where=where, label=escaped(label)),
                )
                for label, slot, path in columns
            ],
            "__KEY_SLOT__": key_slot,
            "__KEY_PARTS__": parts,
            "__KEY_MISSING__": NO_ROW_KEY.format(where=where, key_at=key_at),
            "__KEY_NULL__": NULL_ROW_KEY.format(where=where, key_at=key_at),
            "__SEED_LABEL__": SAMPLE_SEED_LABEL,
            "__SAMPLES__": samples,
            "__JOB_SEED__": job_seed,
            "__TEMPLATE_ID__": template_id,
            "__ROUND__": round_number,
            "__SHARED__": shared,
            "__DUPLICATE__": REPEATED_KEY.format(named=where),
            "__MODULUS__": SEED_MODULUS,
        },
    )


def sample_entry(
    spec: FanOut,
    columns: list[tuple[str, int, list[str | int]]],
    key_slot: int,
    inputs: list[str],
) -> LambdaOpEntry:
    """The expand-mode ``LambdaOp`` that fans each row out into one per sample.

    ``columns`` names each rowwise column by its label, the input slot it reads
    and the parts it drills; ``inputs`` is the distinct nodes the fan-out reads.
    """
    return LambdaOpEntry(
        id=sample_op_id(spec.op_id, spec.scope),
        op=OpType.LAMBDA,
        inputs=inputs,
        fn_name=SAMPLE_FN_NAME,
        code=sample_source(
            columns,
            key_slot,
            spec.key_path,
            spec.samples,
            spec.job_seed,
            spec.template_id,
            spec.round_number,
            spec.pairing is Pairing.SHARED,
            f"{spec.op_kind} '{spec.op_id}'",
        ),
        mode=PythonMode.EXPAND,
    )


def fan_out_samples(
    spec: FanOut,
    columns: list[NodeColumn],
    key_node: str,
    config: GenerationConfig,
) -> SampleFanOut:
    """Rewrite a chat op's columns and seed onto a fan-out over its rows.

    ``columns`` are the chat's rowwise columns, their nodes the internal ids of
    the ops that produce them; the fan-out reads each distinct producer once.
    """
    fan_out_inputs = _fan_out_inputs(columns)
    whole_nodes = [column.node for column in columns if not _column_parts(column.path)]
    if key_node not in fan_out_inputs:
        raise ValueError(
            f"{spec.op_kind} '{spec.op_id}' keyed seed reads '{key_node}'; no column"
            " binds it, so the fan-out cannot key each sample"
        )
    slots: list[tuple[str, int, list[str | int]]] = [
        (column.label, fan_out_inputs.index(column.node), _column_parts(column.path))
        for column in columns
    ]
    entry = sample_entry(spec, slots, fan_out_inputs.index(key_node), fan_out_inputs)
    if whole_nodes:
        entry = entry.model_copy(
            update={"undecoded_columns": list(dict.fromkeys(whole_nodes))}
        )
    label_path = (paths.WHOLE_OUTPUT + SAMPLE_SEED_LABEL).as_dotted()
    return SampleFanOut(
        entry=entry,
        rowwise_columns=[
            column.model_copy(
                update={
                    "path": (paths.WHOLE_OUTPUT + column.label).as_dotted(),
                    "node": entry.id,
                }
            )
            for column in columns
        ],
        seed=NodeRead(node=entry.id, path=label_path),
        # The fan-out already holds the n samples, so each request draws one.
        config=config.model_copy(update={"n": None}),
    )


def _column_parts(path: str | None) -> list[str | int]:
    """The fields a rowwise column's declared read path drills into its value."""
    if not path:
        return []
    dotted = paths.DotPath(path)
    if dotted.is_relative_to(paths.ITEMS):
        dotted = dotted.relative_to(paths.ITEMS)
    field = paths.WHOLE_OUTPUT.relative_to(paths.ITEMS)
    if dotted.is_relative_to(field):
        dotted = dotted.relative_to(field)
    return list(dotted.parts)


def _fan_out_inputs(columns: list[NodeColumn]) -> list[str]:
    """The distinct node ids a fan-out reads its column values from."""
    node_ids: list[str] = []
    for column in columns:
        if column.node not in node_ids:
            node_ids.append(column.node)
    return node_ids


def _native_payload(entry: LambdaOpEntry) -> dict[str, Any]:
    """One generated entry as the underscored payload a native graph names."""
    dumped = entry.model_dump(mode="json", by_alias=True, exclude_none=True)
    payload: dict[str, Any] = {
        "_id": dumped.pop("id"),
        "_op": dumped.pop("op"),
        "_max_iter": dumped.pop("max_iter", None),
        "_inputs": dumped.pop("inputs", []),
    }
    payload.update(dumped)
    return payload


class _NativeSeedOp(BaseModel):
    """The fields of one native op entry a keyed-seed rewrite reads.

    A native entry writes ``_op``, ``_inputs`` and ``_max_iter``. ``config``
    and ``rowwise_template`` stay as written: the typed reader validates them
    once the rewrite has replaced the key form with the generated column. A
    seed is the key form or a column read, which Pydantic tells apart by its
    fields.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: StrictStr = Field(validation_alias=AliasChoices("id", "_id"))
    op: StrictStr = Field(validation_alias=AliasChoices("op", "_op"))
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    rowwise_template: Any = None
    rowwise_columns: ColumnTable | None = None
    config: Any = {}
    seed: SeedForm | None = None
    rowwise_seed: SeedForm | None = None

    def key_seed(self) -> tuple[str, KeySeed] | None:
        """This op's key form with the field it sits in, or ``None`` for none."""
        field = SEED_FIELDS.get(self.op)
        if field is None:
            return None
        carried = self.seed if field == "seed" else self.rowwise_seed
        return (field, carried) if isinstance(carried, KeySeed) else None


def rewrite_native_keys(
    graph: dict[str, dict[str, Any]], *, job_seed: int
) -> dict[str, dict[str, Any]]:
    """Rewrite every key-form seed of a native graph in place.

    A Lambda's ``seed`` must be a key form; a chat's or completion's
    ``rowwise_seed`` may also be a plain column read, which is left for the
    typed reader. The generated
    row function is inserted before its reader, and the reader lists it as an
    input. A chat's key form that draws several samples per row gets the
    fan-out instead, and reads its columns and seed from it.
    """
    rewritten: dict[str, dict[str, Any]] = {}
    for op_id, op in graph.items():
        try:
            native = _NativeSeedOp.model_validate(op)
        except ValidationError:
            # An entry this pass cannot read is the typed reader's to refuse.
            rewritten[op_id] = op
            continue
        if (
            native.op == LAMBDA_OP
            and isinstance(native.seed, NodeRead)
            and not isinstance(native.seed, KeySeed)
        ):
            raise ValueError(
                f"LambdaOp '{op_id}' seed: key: Field required; a Lambda's seed"
                " derives each row's seed from its key"
            )
        keyed = native.key_seed()
        if keyed is None:
            rewritten[op_id] = op
            continue
        field, spec = keyed
        target = key_target(spec, native.op, _native_samples(op_id, native))
        if target.node not in native.inputs:
            raise ValueError(
                f"{native.op} '{op_id}' seed reads '{target.node}', which is not listed"
                " in the op's inputs; add it there so the seed's producer is built"
                " before it"
            )
        if target.samples > 1:
            bound, generated = _native_sample(op, native, op_id, spec, target, job_seed)
            generated_id = bound["_inputs"][-1]
        else:
            generated_entry = seed_entry(
                op_id, native.op, spec, target.node, job_seed, None, NATIVE_SCOPE
            )
            generated = _native_payload(generated_entry)
            generated_id = generated["_id"]
            bound = {
                **op,
                field: seed_read(generated_id).model_dump(exclude_none=True),
                "_inputs": [*native.inputs, generated_id],
            }
        if generated_id in graph:
            raise ValueError(
                f"{native.op} '{op_id}' keyed seed generates the id"
                f" '{generated_id}', which the graph already holds; rename that op"
                " so the generated row function has its own id"
            )
        rewritten[generated_id] = generated
        rewritten[op_id] = bound
    return rewritten


def _native_samples(op_id: str, native: _NativeSeedOp) -> GenerationConfig | None:
    """The generation config a native chat key form reads, for a chat only.

    Only a keyed chat asks for it, so an op with no key form never has its
    config built here: the typed reader reports every op's config errors.
    """
    if native.op != CHAT_OP:
        return None
    return _native_config(op_id, native.op, native.config)


def _native_config(op_id: str, op_kind: str, config: Any) -> GenerationConfig:
    """One native chat's config, refused with the field path the reader names."""
    try:
        return _NATIVE_CONFIG.validate_python(config)
    except ValidationError as exc:
        raise ValueError(f"{op_kind} '{op_id}' config: {describe_errors(exc)}") from exc


def _native_sample(
    op: dict[str, Any],
    native: _NativeSeedOp,
    op_id: str,
    spec: KeySeed,
    target: KeyTarget,
    job_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The chat entry and fan-out a native key form with samples rewrites to."""
    config = _native_samples(op_id, native)
    if config is None:
        raise ValueError(
            f"{native.op} '{op_id}' cannot draw several samples per row; only a"
            " chat op takes config.n"
        )
    columns = read_sample_columns(op_id, native.rowwise_columns)
    fan_out = fan_out_samples(
        FanOut(
            op_id=op_id,
            op_kind=native.op,
            key_node=target.node,
            key_path=target.path,
            samples=target.samples,
            job_seed=job_seed,
            round_number=None,
            template_id=op_id,
            scope=NATIVE_SCOPE,
            pairing=target.pairing,
        ),
        columns,
        target.node,
        config,
    )
    written = {key: value for key, value in native.config.items() if key != "n"}
    bound = {
        **op,
        "rowwise_columns": [
            column.model_dump(exclude_none=True) for column in fan_out.rowwise_columns
        ],
        "config": written,
        "_inputs": [node for node in native.inputs if node not in fan_out.entry.inputs]
        + [fan_out.entry.id],
    }
    bound[SEED_FIELDS[native.op]] = fan_out.seed.model_dump(exclude_none=True)
    return bound, _native_payload(fan_out.entry)
