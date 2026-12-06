"""Deriving a per-row seed from a row key, through a generated row LambdaOp."""

import ast
import hashlib
import inspect
import json
from functools import cache
from typing import Any

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    TypeAdapter,
)

from lumilake_server import paths
from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import KeySeed, NodeRead, Pairing, PythonMode
from lumilake_server.ops.llm_ops import check_rowwise_seed
from lumilake_server.ops.spec_validation import validate_fields, validate_union
from lumilake_server.ops.util_ops import SEED_STEP_KEY
from lumilake_server.parser import seed_fn_template as seed_module
from lumilake_server.parser.common import make_id

SEED_SUFFIX = "__seed"
SEED_FN_NAME = "seed_for_row"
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


def key_parts(path: str) -> list[str]:
    """The field names a key path drills below ``items``."""
    if not path:
        return []
    dotted = paths.DotPath(path)
    if not dotted.is_relative_to(paths.ITEMS):
        raise ValueError(f"key path must start with 'items.', got '{path}'")
    parts = [str(part) for part in dotted.relative_to(paths.ITEMS).parts]
    if parts[:1] == [paths.WHOLE_OUTPUT.name]:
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


def seed_source(
    fn_name: str,
    job_seed: int,
    template_id: str,
    round_number: int | None,
    parts: list[str],
    op_kind: str,
    shared: bool,
) -> str:
    """The source of a keyed-seed row function, which returns one row's seed."""
    named = f"{op_kind} '{template_id}'"
    columns = paths.DotPath(*parts).as_dotted() or "<the value itself>"
    source = _template_source()
    source = source.replace("def seed_for_row(", f"def {fn_name}(", 1)
    for placeholder, value in (
        ("__KEY_PARTS__", repr(parts)),
        (
            "__MISSING__",
            repr(
                _seed_message(
                    f"{named} has no row key in the value with path {columns}:"
                )
            ),
        ),
        ("__NULL__", repr(_seed_message(f"{named} has a null row key in {columns}:"))),
        ("__DUPLICATE__", repr(_duplicate_message(named))),
        ("__UNIQUE__", repr(not shared)),
        ("__JOB_SEED__", repr(job_seed)),
        ("__TEMPLATE_ID__", repr(template_id)),
        ("__ROUND_NUMBER__", repr(round_number)),
        ("__MODULUS__", repr(SEED_MODULUS)),
    ):
        source = source.replace(placeholder, value, 1)
    return source


@cache
def _template_source() -> str:
    """The task source: the module's imports, its state, and the row function.

    The slice holds the module's text from its first import to the end of
    ``seed_for_row``; the annotations lint requires stay out, since the task's
    namespace has no dict for them.
    """
    source = inspect.getsource(seed_module)
    tree = ast.parse(source)
    start = next(
        node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    )
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "seed_for_row"
    )
    lines = source.splitlines(keepends=True)
    return "".join(lines[start.lineno - 1 : function.end_lineno]).replace(
        "_SEEN: dict[str, int] = {}", "_SEEN = {}"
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


def key_target(
    op_id: str,
    spec: KeySeed,
    op_kind: str,
    rowwise_template: str | None,
    config: Any,
) -> tuple[str, str, Pairing]:
    """The ``(node, path)`` a key form reads and its pairing, checked for this op."""
    column = spec.key
    if op_kind == CHAT_OP:
        if not isinstance(config, dict):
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
    return column.node, column.path, spec.pairing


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
            SEED_FN_NAME,
            job_seed,
            op_id if template_id is None else template_id,
            round_number,
            key_parts(key_path),
            op_kind,
            pairing is Pairing.SHARED,
        ),
        "mode": PythonMode.ROW.value,
        SEED_STEP_KEY: True,
    }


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
    config: Any = {}
    seed: KeySeed | NodeRead | None = None
    rowwise_seed: KeySeed | NodeRead | None = None

    def key_seed(self) -> tuple[str, KeySeed] | None:
        """This op's key form with the field it sits in, or ``None`` for none."""
        return key_seed_of(self.op, self.seed, self.rowwise_seed)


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
        node_ref, path, pairing = key_target(
            op_id,
            spec,
            native.op,
            native.rowwise_template,
            native.config,
        )
        if node_ref not in native.inputs:
            raise ValueError(
                f"{native.op} '{op_id}' seed reads '{node_ref}', which is not listed in"
                " the op's inputs; add it there so the seed's producer is built before"
                " it"
            )
        generated = seed_op(
            op_id,
            node_ref,
            path,
            job_seed,
            None,
            native.op,
            pairing=pairing,
        )
        if generated["_id"] in graph:
            raise ValueError(
                f"{native.op} '{op_id}' keyed seed generates the id"
                f" '{generated['_id']}', which the graph already holds; rename that op"
                " so the generated row function has its own id"
            )
        rewritten[generated["_id"]] = generated
        rewritten[op_id] = {
            **op,
            field: {"node": generated["_id"], "path": paths.WHOLE_OUTPUT.as_dotted()},
            "_inputs": [*native.inputs, generated["_id"]],
        }
    return rewritten
