"""YAML emitter for the Lambda op."""

from typing import Any

from lumilake_server.ops.spec_validation import validate_fields
from lumilake_server.ops.util_ops import LambdaEntry

from .common import EmitContext


def emit_lambda_op(op_dict: dict[str, Any], ctx: EmitContext) -> None:
    """Fill in a ``LambdaOp`` entry from its YAML fields.

    The entry is validated into the user's field model, so a key the model does
    not name is an error that names it instead of a field that is dropped.
    """
    entry = ctx.entry
    spec = validate_fields(LambdaEntry, entry.fields, f"LambdaOp '{entry.id}'")
    op_dict.update(spec.model_dump(by_alias=True, exclude_none=True))
