"""The ``ParseOp``: parse one value per row, marking a row it cannot parse."""

from typing import Any, Self

from lumilake_server.data_specs import ParseOnFail, ParseSpec
from lumilake_server.ops.ops import FunctionalOp, Op
from lumilake_server.ops.spec_validation import validate_fields

PARSE_OP = "ParseOp"


def build_parse_spec(fields: dict[str, Any], where: str) -> ParseSpec:
    """Validate one `ParseOp` entry, naming the op and field in the error."""
    return validate_fields(ParseSpec, fields, where)


@Op.registry.register(PARSE_OP)
class ParseOp(FunctionalOp):
    """Parse each row's value with ``format`` or ``pattern``."""

    spec: ParseSpec

    def __init__(self, inputs: list[Op] | Op, spec: ParseSpec) -> None:
        entries = [inputs] if isinstance(inputs, Op) else inputs
        if len(entries) != 1:
            raise ValueError(f"ParseOp takes exactly one input, got {len(entries)}")
        super().__init__(entries)
        self.spec = spec

    @property
    def row_source(self) -> Op:
        return self.inputs[0]

    @property
    def emits_markers(self) -> bool:
        """Whether an unparsable row becomes a failed-record marker."""
        return self.spec.on_fail is ParseOnFail.MARKER

    @property
    def parse_spec(self) -> ParseSpec:
        """The parse step's spec, as the python task carries it."""
        return self.spec

    def _serialize(self) -> dict[str, Any]:
        return self.spec.model_dump(exclude_none=True)

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        fields = {key: value for key, value in data.items() if not key.startswith("_")}
        spec = build_parse_spec(fields, f"ParseOp '{data['_id']}'")
        return cls([other_ops[inp] for inp in data["_inputs"]], spec)


def parse_op(inputs: list[Op] | Op, spec: ParseSpec) -> ParseOp:
    return ParseOp(inputs, spec)
