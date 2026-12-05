"""Deriving a per-row seed from a row key, through a generated row LambdaOp."""

import hashlib
import json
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

from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import KeySeed, NodeRead, Pairing, PythonMode
from lumilake_server.ops.llm_ops import check_rowwise_seed
from lumilake_server.ops.spec_validation import validate_fields, validate_union
from lumilake_server.ops.util_ops import SEED_STEP_KEY, UNDECODED_COLUMN_KEY
from lumilake_server.parser.common import make_id
from lumilake_server.runtime import scripts

SEED_SUFFIX = "__seed"
SEED_FN_NAME = "seed_for_row"
SAMPLE_SUFFIX = "__sample"
SAMPLE_FN_NAME = "samples_for_row"
SAMPLE_SEED_LABEL = "__seed"
_OUTPUT = "output"
SEED_MODULUS = 2**31

LAMBDA_OP = "LambdaOp"
CHAT_OP = "LLMChatOp"
SEED_FIELDS = {LAMBDA_OP: "seed", CHAT_OP: "rowwise_seed"}
"""The op kinds a key form fits, and the field each carries it in."""
DATA_OP = "DataOp"
INPUT_OP = "InputOp"

_SEED_FORM: TypeAdapter[NodeRead | KeySeed] = TypeAdapter(NodeRead | KeySeed)
"""A seed in either form: a column read, or a key that derives it per row."""


def keyed_seed(
    job_seed: int, template_id: str, round_number: int | None, key: Any
) -> int:
    """The seed the generated row function draws for one ``(op, round, key)``."""
    payload = json.dumps(
        [job_seed, template_id, round_number, key],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % SEED_MODULUS


def read_key_seed(op_id: str, op_kind: str, field: str, entry: Any) -> KeySeed:
    """One op entry's key form, naming the op and field in the error."""
    return validate_fields(KeySeed, entry, f"{op_kind} '{op_id}' {field}")


def read_seed_spec(
    op_id: str, op_kind: str, field: str, entry: Any
) -> NodeRead | KeySeed:
    """One op entry's seed in either form, naming the op and field in the error."""
    return validate_union(_SEED_FORM, entry, f"{op_kind} '{op_id}' {field}")


class NodeColumn(BaseModel):
    """A rowwise column entry read from a node's output at an optional path."""

    model_config = ConfigDict(extra="allow")

    label: str
    node: str
    path: str | None = None


_SAMPLE_COLUMNS: TypeAdapter[list[NodeColumn]] = TypeAdapter(list[NodeColumn])


def read_sample_columns(op_id: str, columns: Any) -> list[NodeColumn]:
    """The fan-out's node columns, refusing a literal column or the seed label."""
    if not columns:
        raise ValueError(f"LLMChatOp '{op_id}' config.n > 1 needs rowwise_columns")
    try:
        validated = _SAMPLE_COLUMNS.validate_python(columns)
    except ValidationError as exc:
        error = exc.errors(include_url=False)[0]
        where = "".join(
            f"[{part}]" if isinstance(part, int) else f".{part}"
            for part in error["loc"]
        )
        message = error["msg"].removeprefix("Value error, ")
        raise ValueError(
            f"LLMChatOp '{op_id}' config.n > 1 needs node columns;"
            f" rowwise_columns{where}: {message}"
        ) from exc
    for column in validated:
        if column.label == SAMPLE_SEED_LABEL:
            raise ValueError(
                f"LLMChatOp '{op_id}' config.n > 1 labels a rowwise column"
                f" '{SAMPLE_SEED_LABEL}', which the fan-out writes its sample seed to;"
                " rename that column"
            )
    return validated


def key_parts(path: str) -> list[str]:
    """The field names a key path drills below ``items``."""
    if not path:
        return []
    if not path.startswith("items."):
        raise ValueError(f"key path must start with 'items.', got '{path}'")
    parts = [part for part in path[len("items.") :].split(".") if part]
    if parts[:1] == [_OUTPUT]:
        parts = parts[1:]
    return parts


def key_cells(values: list[Any], parts: list[str]) -> list[Any]:
    """The key each row of a literal or forwarded key column carries."""
    return [_decode_cell(value, parts) for value in values]


def _decode_cell(value: Any, parts: list[str]) -> Any:
    """One row's key out of its raw cell, or ``None`` with no key to compare."""
    for index, part in enumerate(parts):
        if isinstance(value, str):
            try:
                decoded = json.loads(value)
            except ValueError:
                return None
            value = decoded if isinstance(decoded, (dict, list)) else value
            if index and isinstance(value, str):
                return None
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return None
    return value


def check_unique(op_id: str, op_kind: str, keys: list[Any], pairing: Pairing) -> None:
    """Refuse a repeated key unless the form declares shared pairing."""
    if pairing is Pairing.SHARED:
        return
    seen: dict[str, int] = {}
    for index, key in enumerate(keys):
        if key is None:
            continue
        identity = json.dumps(key, sort_keys=True, separators=(",", ":"))
        first = seen.get(identity)
        if first is not None:
            raise ValueError(
                f"{op_kind} '{op_id}' derives one seed per key, but rows {first} and"
                f" {index} share the key {identity}; declare 'pairing: shared' if the"
                " same key should draw the same seed"
            )
        seen[identity] = index


def check_native_key_duplicates(
    graph: dict[str, dict[str, Any]], inputs: dict[str, list[str]]
) -> None:
    """Refuse a repeated key over a native graph's whole input set, before slicing."""
    native_ops = {op_id: NativeSeedOp.model_validate(op) for op_id, op in graph.items()}
    producers: dict[str, list[Any]] = {}
    for op_id, native in native_ops.items():
        if native.op == INPUT_OP and native.name is not None:
            producers[op_id] = inputs.get(native.name, [])
        elif native.op == DATA_OP and native.data is not None:
            producers[op_id] = native.data
    for op_id, native in native_ops.items():
        keyed = native.key_seed()
        if keyed is None or native.op is None:
            continue
        _field, spec = keyed
        values = producers.get(spec.key.node)
        if values is None:
            continue
        check_unique(
            op_id,
            native.op,
            key_cells(values, key_parts(spec.key.path)),
            spec.pairing,
        )


def seed_op_id(chat_op_id: str, scope: str | None = None) -> str:
    """The id of the row function generated for one op, held by no user op."""
    if scope is None:
        return f"{chat_op_id}{SEED_SUFFIX}"
    return make_id(scope, "seed", chat_op_id)


def sample_op_id(chat_op_id: str, scope: str | None = None) -> str:
    """The id of the fan-out function generated for one op, held by no user op."""
    if scope is None:
        return f"{chat_op_id}{SAMPLE_SUFFIX}"
    return make_id(scope, "sample", chat_op_id)


def seed_source(
    job_seed: int,
    template_id: str,
    round_number: int | None,
    parts: list[str],
    op_kind: str,
    shared: bool,
) -> str:
    """The source of a keyed-seed row function, which returns one row's seed."""
    named = f"{op_kind} '{template_id}'"
    columns = ".".join(parts) or "<the value itself>"
    return scripts.program_text(
        "seed",
        {
            "_SEEN": {},
            "_PARTS": parts,
            "_MISSING": _seed_message(
                f"{named} has no row key in the value with path {columns}:"
            ),
            "_NULL": _seed_message(f"{named} has a null row key in {columns}:"),
            "_DUPLICATE": _duplicate_message(named),
            "_UNIQUE": not shared,
            "_JOB_SEED": job_seed,
            "_TEMPLATE_ID": template_id,
            "_ROUND": round_number,
            "_MODULUS": SEED_MODULUS,
        },
    )


def _seed_message(message: str) -> str:
    """One runtime message with its value placeholder appended.

    The rendered source interpolates it with ``%``, so a literal ``%`` in the
    message is escaped for that interpolation.
    """
    return message.replace("%", "%%") + " %s"


def _duplicate_message(named: str) -> str:
    """The refusal for a repeated key inside one task, naming both rows."""
    return (
        named.replace("%", "%%")
        + " derives one seed per key, but rows %r and %r of this task share a key;"
        " declare pairing: shared if the same key should draw the same seed"
    )


@dataclass(frozen=True)
class KeyTarget:
    """Where a key form reads each row's key, how it pairs, and its samples."""

    node: str
    path: str
    pairing: Pairing
    samples: int


def key_target(
    op_id: str,
    spec: KeySeed,
    op_kind: str,
    rowwise_template: str | None,
    config: dict[str, Any] | str | None,
) -> KeyTarget:
    """The key form's column, pairing and samples per row, checked for this op."""
    column = spec.key
    samples = 1
    if op_kind == CHAT_OP:
        if config is None:
            config = {}
        elif not isinstance(config, dict):
            raise ValueError(f"{op_kind} '{op_id}' config must be a mapping")
        try:
            generation_config = GenerationConfig(**config)
        except TypeError as exc:
            raise ValueError(f"{op_kind} '{op_id}' config is not valid: {exc}") from exc
        check_rowwise_seed(
            column,
            rowwise_template,
            generation_config,
            op_id,
        )
        samples = generation_config.n or 1
    return KeyTarget(column.node, column.path, spec.pairing, samples)


def seed_op(
    op_id: str,
    key_node: str,
    key_path: str,
    job_seed: int,
    round_number: int | None,
    op_kind: str,
    template_id: str | None = None,
    scope: str | None = None,
    pairing: Pairing = Pairing.UNIQUE,
) -> dict[str, Any]:
    """The row-mode ``LambdaOp`` that returns each row's seed from its key."""
    return {
        "_id": seed_op_id(op_id, scope),
        "_op": LAMBDA_OP,
        "_max_iter": None,
        "_inputs": [key_node],
        "fn_name": SEED_FN_NAME,
        "_code": seed_source(
            job_seed,
            op_id if template_id is None else template_id,
            round_number,
            key_parts(key_path),
            op_kind,
            pairing is Pairing.SHARED,
        ),
        "mode": PythonMode.ROW,
        SEED_STEP_KEY: True,
    }


def sample_source(
    columns: list[tuple[str, int, list[str]]],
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
    key_at = ".".join(parts) or "<the value itself>"
    return scripts.program_text(
        "sample",
        {
            "_SEEN": {},
            "_COLUMNS": [
                (
                    label,
                    slot,
                    path,
                    _seed_message(f"{where} has no value for {label!r}:"),
                )
                for label, slot, path in columns
            ],
            "_KEY_SLOT": key_slot,
            "_KEY_PARTS": parts,
            "_KEY_MISSING": _seed_message(f"{where} has no row key at {key_at}:"),
            "_KEY_NULL": _seed_message(f"{where} has a null row key at {key_at}:"),
            "_SEED_LABEL": SAMPLE_SEED_LABEL,
            "_SAMPLES": samples,
            "_JOB_SEED": job_seed,
            "_TEMPLATE_ID": template_id,
            "_ROUND": round_number,
            "_SHARED": shared,
            "_DUPLICATE": _duplicate_message(where),
            "_MODULUS": SEED_MODULUS,
        },
    )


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
    scope: str | None
    pairing: Pairing


def sample_op(
    spec: FanOut,
    columns: list[tuple[str, int, list[str]]],
    key_slot: int,
) -> dict[str, Any]:
    """The expand-mode ``LambdaOp`` that fans each row out into one per sample."""
    return {
        "_id": sample_op_id(spec.op_id, spec.scope),
        "_op": "LambdaOp",
        "_max_iter": None,
        "_inputs": [],
        "fn_name": SAMPLE_FN_NAME,
        "_code": sample_source(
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
        "mode": PythonMode.EXPAND,
    }


def rewire_sample_fan_out(
    op: dict[str, Any], spec: FanOut, field: str
) -> dict[str, Any]:
    """Point a chat op's columns and seed at a fan-out over its rows, one per sample."""
    op_id = spec.op_id
    bound = NativeSeedOp.model_validate(op)
    columns = read_sample_columns(op_id, bound.rowwise_columns)
    fan_out_inputs = _fan_out_inputs(columns)
    whole_nodes = [column.node for column in columns if not _column_parts(column.path)]
    if spec.key_node not in fan_out_inputs:
        raise ValueError(
            f"{spec.op_kind} '{op_id}' keyed seed reads '{spec.key_node}'; no column"
            " binds it, so the fan-out cannot key each sample"
        )
    slots: list[tuple[str, int, list[str]]] = [
        (
            column.label,
            fan_out_inputs.index(column.node),
            _column_parts(column.path),
        )
        for column in columns
    ]
    seed_dict = sample_op(spec, slots, fan_out_inputs.index(spec.key_node))
    seed_dict["_inputs"] = fan_out_inputs
    if whole_nodes:
        seed_dict[UNDECODED_COLUMN_KEY] = list(dict.fromkeys(whole_nodes))
    fan_out = seed_dict["_id"]
    op["rowwise_columns"] = [
        column.model_copy(
            update={"path": f"items.output.{column.label}", "node": fan_out}
        ).model_dump(exclude_none=True)
        for column in columns
    ]
    # The fan-out already holds the n samples, so each request draws one.
    config = dict(bound.config) if isinstance(bound.config, dict) else {}
    config.pop("n", None)
    op["config"] = config
    op["_inputs"] = [node for node in bound.inputs if node not in fan_out_inputs]
    op[field] = {"node": fan_out, "path": f"items.output.{SAMPLE_SEED_LABEL}"}
    if fan_out not in op["_inputs"]:
        op["_inputs"].append(fan_out)
    return seed_dict


def _column_parts(path: str | None) -> list[str]:
    """The fields a rowwise column's declared read path drills into its value."""
    if not path:
        return []
    parts = [part for part in path.split(".") if part]
    if parts[:1] == ["items"]:
        parts = parts[1:]
    if parts[:1] == [_OUTPUT]:
        parts = parts[1:]
    return parts


def _fan_out_inputs(columns: list[NodeColumn]) -> list[str]:
    """The distinct node ids a fan-out reads its column values from."""
    node_ids: list[str] = []
    for column in columns:
        if column.node not in node_ids:
            node_ids.append(column.node)
    return node_ids


class SeedEntry(BaseModel):
    """The fields of one op entry a keyed-seed check and rewrite read.

    A YAML entry writes ``id`` and ``op``; a native entry writes ``_op`` and
    an InputOp its ``name``. The base reads every field a check or a rewrite
    needs from either form; each door subclasses it to tighten the fields only
    its own entries must satisfy (see ``YamlSeedOp`` and
    ``NativeSeedOp``). ``config`` and ``rowwise_template`` stay as written:
    ``key_target`` names the op in their errors, which a field-level
    validation would not. A seed is the key form or a column read, which
    Pydantic tells apart by its fields.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: StrictStr | None = None
    op: StrictStr | None = Field(
        default=None, validation_alias=AliasChoices("op", "_op")
    )
    name: StrictStr | None = None
    data: Any = None
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    rowwise_template: Any = None
    rowwise_columns: list[Any] | None = None
    config: Any = {}
    seed: KeySeed | NodeRead | None = None
    rowwise_seed: KeySeed | NodeRead | None = None

    def key_seed(self) -> tuple[str, KeySeed] | None:
        """This op's key form with the field it sits in, or ``None`` for none."""
        return key_seed_of(self.op, self.seed, self.rowwise_seed)

    @property
    def op_seed(self) -> KeySeed | NodeRead | None:
        """The seed this op declares under its own kind's field."""
        if self.op == LAMBDA_OP:
            return self.seed
        if self.op == CHAT_OP:
            return self.rowwise_seed
        return None

    @property
    def seed_field(self) -> str:
        """The field this op's kind declares its seed under."""
        return "seed" if self.op == LAMBDA_OP else "rowwise_seed"

    def bound_for(self, path: str, seed_id: str) -> dict[str, Any]:
        """The op dict with its own seed field and inputs bound to ``seed_id``."""
        return {
            **self.model_dump(by_alias=True, exclude_none=True),
            self.seed_field: {"node": seed_id, "path": path},
            "_inputs": [*self.inputs, seed_id],
        }


class YamlSeedOp(SeedEntry):
    """A YAML op entry: it names itself and may hold literal rows."""

    model_config = ConfigDict(extra="ignore")

    id: StrictStr
    op: StrictStr


class NativeSeedOp(SeedEntry):
    """A native op entry: a ``DataOp``'s ``data`` is its list of rows."""

    data: list[Any] | None = None


def key_seed_of(
    op: str | None,
    seed: KeySeed | NodeRead | None,
    rowwise_seed: KeySeed | NodeRead | None,
) -> tuple[str, KeySeed] | None:
    """The key form one op entry carries in its seed field, or ``None`` for none.

    A LambdaOp keeps its seed in ``seed`` and a chat op in ``rowwise_seed``;
    either field holds a column read when the entry is not a key form.
    """
    field = SEED_FIELDS.get(op) if op is not None else None
    if field is None:
        return None
    carried = seed if field == "seed" else rowwise_seed
    return (field, carried) if isinstance(carried, KeySeed) else None


def rewrite_native_keys(
    graph: dict[str, dict[str, Any]], *, job_seed: int
) -> dict[str, dict[str, Any]]:
    """Rewrite every key-form seed of a native graph in place."""
    rewritten: dict[str, dict[str, Any]] = {}
    for op_id, op in graph.items():
        native = NativeSeedOp.model_validate(op)
        keyed = native.key_seed()
        if keyed is None or native.op is None:
            rewritten[op_id] = op
            continue
        field, spec = keyed
        target = key_target(
            op_id,
            spec,
            native.op,
            native.rowwise_template,
            native.config,
        )
        if target.node not in native.inputs:
            raise ValueError(
                f"{native.op} '{op_id}' seed reads '{target.node}', which is not listed"
                " in the op's inputs; add it there so the seed's producer is built"
                " before it"
            )
        if target.samples > 1:
            bound = {**op}
            generated = rewire_sample_fan_out(
                bound,
                FanOut(
                    op_id=op_id,
                    op_kind=native.op,
                    key_node=target.node,
                    key_path=target.path,
                    samples=target.samples,
                    job_seed=job_seed,
                    round_number=None,
                    template_id=op_id,
                    scope=None,
                    pairing=target.pairing,
                ),
                field,
            )
        else:
            generated = seed_op(
                op_id,
                target.node,
                target.path,
                job_seed,
                None,
                native.op,
                pairing=target.pairing,
            )
            bound = native.bound_for("items.output", generated["_id"])
        if generated["_id"] in graph:
            raise ValueError(
                f"{native.op} '{op_id}' keyed seed generates the id"
                f" '{generated['_id']}', which the graph already holds; rename that op"
                " so the generated row function has its own id"
            )
        rewritten[generated["_id"]] = generated
        rewritten[op_id] = bound
    return rewritten
