"""YAML emitter for the Lambda op."""

from typing import Any

from lumilake_server.ops.spec_validation import validate_fields
from lumilake_server.ops.util_ops import LambdaEntry, check_seed_mode
from lumilake_server.parser.keyed_seed import LAMBDA_OP, read_key_seed

from .common import EmitContext, emit_keyed_seed


def emit_lambda_op(op_dict: dict[str, Any], ctx: EmitContext) -> None:
    """Fill in a ``LambdaOp`` entry from its YAML fields.

    The entry is validated into the user's field model, so a key the model does
    not name is an error that names it instead of a field that is dropped. A
    keyed ``seed`` stays out of that validation: it is read as a key form and
    lowered to the column the step draws from.
    """
    entry = ctx.entry
    seed = entry.fields.get("seed")
    key_seed = (
        None if seed is None else read_key_seed(entry.id, LAMBDA_OP, "seed", seed)
    )
    fields = {name: value for name, value in entry.fields.items() if name != "seed"}
    spec = validate_fields(LambdaEntry, fields, f"LambdaOp '{entry.id}'")
    op_dict.update(spec.model_dump(by_alias=True, exclude_none=True))
    if key_seed is not None:
        check_seed_mode(spec.mode, f"LambdaOp '{entry.id}'")
        emit_keyed_seed(op_dict, ctx, key_seed, "seed", LAMBDA_OP)
