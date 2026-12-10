"""Deriving a per-row seed from a row key through a generated row LambdaOp.

A key form on a Lambda's ``seed`` or a chat's ``rowwise_seed`` becomes a
generated row-mode ``LambdaOp`` that returns each row's seed, and the reader
reads that node's whole output. The generated function is the program
``runtime/scripts/seed_task.py`` rendered with the op's own values, over the
shared helpers in ``seed_helpers.py``, so the draw is the PRF
:func:`keyed_seed` computes: the first 8 bytes of SHA-256 over
``[job seed, op id, round, key]`` as canonical JSON, reduced mod 2^31.

The YAML lowering queues the generated entry where it lowers the reader; a
native graph, which is validated entry by entry and never lowered, is
rewritten here first so its key form reaches the same typed reader.
"""

from typing import Any

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    ValidationError,
)

from lumilake_server import paths
from lumilake_server.data_specs import (
    KeySeed,
    NodeRead,
    Pairing,
    PythonMode,
    SeedForm,
)
from lumilake_server.ops.entries import LambdaOpEntry, OpType
from lumilake_server.parser.common import make_id
from lumilake_server.runtime.scripts.render import program, render
from lumilake_server.runtime.scripts.seed_helpers import seed_prf

SEED_PREFIX = "seed"
"""The id prefix of a key form's generated row function; no op type has it."""
NATIVE_SCOPE = "native"
"""The scope a native graph's generated row function id derives from."""
SEED_FN_NAME = "seed_for_row"
SEED_MODULUS = 2**31

LAMBDA_OP = "LambdaOp"
CHAT_OP = "LLMChatOp"
SEED_FIELDS = {LAMBDA_OP: "seed", CHAT_OP: "rowwise_seed"}
"""The op kinds a key form fits, and the field each carries it in."""

NO_KEY: str = "{named} has no row key in the value with path {columns}: %s"
"""The runtime refusal for a row whose key path finds nothing, with its row."""
NULL_KEY: str = "{named} has a null row key in {columns}: %s"
"""The runtime refusal for a row whose key is null, with its row."""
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
    parts: list[str],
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


def keyed_seed(
    job_seed: int, template_id: str, round_number: int | None, key: Any
) -> int:
    """The seed the generated row function draws for one ``(op, round, key)``."""
    return seed_prf(job_seed, template_id, round_number, key, SEED_MODULUS)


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


def seed_op_id(op_id: str, scope: str) -> str:
    """The id of the row function generated for one op, held by no user op.

    It goes through :func:`make_id` like every other op id, so an op id that
    already names a user op cannot collide with it, and a graph key that is not
    an internal id (a native graph's user id) still yields a distinct entry.
    """
    return make_id(scope, SEED_PREFIX, op_id)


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

    A Lambda's ``seed`` must be a key form; a chat's ``rowwise_seed`` may also
    be a plain column read, which is left for the typed reader. The generated
    row function is inserted before its reader, and the reader lists it as an
    input.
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
        key_node = spec.key.node
        if key_node not in native.inputs:
            raise ValueError(
                f"{native.op} '{op_id}' seed reads '{key_node}', which is not listed"
                " in the op's inputs; add it there so the seed's producer is built"
                " before it"
            )
        generated = _native_payload(
            seed_entry(op_id, native.op, spec, key_node, job_seed, None, NATIVE_SCOPE)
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
            field: seed_read(generated["_id"]).model_dump(exclude_none=True),
            "_inputs": [*native.inputs, generated["_id"]],
        }
    return rewritten
