"""The one reader of a native graph payload: its ``_id``, ``_op``, ``_inputs``
and ``_max_iter`` keys mapped onto the typed op entries."""

from typing import Annotated, Any

from pydantic import Field, TypeAdapter, ValidationError

from lumilake_server.ops.entries import OpEntry, OpEntryKind

from .common import ParsedGraph

_WIRING = {
    "_id": "id",
    "_op": "op",
    "_inputs": "inputs",
    "_max_iter": "max_iter",
}
"""The native payload keys, read into the entry field each one names."""

_ENTRY: TypeAdapter[OpEntry] = TypeAdapter(
    Annotated[OpEntryKind, Field(discriminator="op")]
)


def read_native_graph(
    payload: Any,
    inputs: dict[str, list[str]] | None = None,
    where: str = "workflow",
) -> ParsedGraph:
    """Read a native graph payload once, naming the op and field on failure."""
    if not isinstance(payload, dict):
        raise ValueError(f"{where} must be an object")
    ops_payload = payload["graph"] if "graph" in payload else payload
    if not isinstance(ops_payload, dict):
        raise ValueError(f"{where} 'graph' must map op ids to op payloads")
    stored = payload.get("inputs", {}) if "graph" in payload else {}
    if not isinstance(stored, dict):
        raise ValueError(f"{where} 'inputs' must map names to value lists")
    effective_inputs = inputs if inputs is not None else stored
    context = {"check_row_order": True}
    ops: dict[str, OpEntry] = {}
    for op_id, op_payload in ops_payload.items():
        if not isinstance(op_payload, dict):
            raise ValueError(f"{where}: op '{op_id}' must be an object")
        fields = {_WIRING.get(key, key): value for key, value in op_payload.items()}
        if op_payload.get("_op") == "DataRetrievalOp":
            spec = op_payload.get("data_spec")
            if isinstance(spec, dict):
                fields.pop("data_spec", None)
                fields.update(spec)
        fields.setdefault("id", op_id)
        if "_inputs" not in op_payload and "inputs" not in op_payload:
            fields["inputs"] = []
        try:
            entry = _ENTRY.validate_python(fields, context=context)
        except ValidationError as exc:
            op_type = op_payload.get("_op", "")
            raise ValueError(
                f"{where}: op '{op_id}': {_problems(exc, str(op_type), op_id)}"
            ) from None
        if entry.id != op_id:
            raise ValueError(
                f"{where}: op '{op_id}' carries the id '{entry.id}'; a graph key and"
                " its op's '_id' must name the same op"
            )
        ops[op_id] = entry
    return ParsedGraph(ops=ops, inputs=effective_inputs)


def _problems(exc: ValidationError, op_type: str, op_id: str) -> str:
    """Each error as ``field: message``, a retrieval's spec named by its op."""
    parts: list[str] = []
    for error in exc.errors():
        field = ".".join(str(part) for part in error["loc"])
        message = error["msg"].removeprefix("Value error, ")
        if op_type == "DataRetrievalOp" and error["type"] == "value_error":
            parts.append(f"DataRetrievalOp '{op_id}' data_spec: {message}")
            continue
        if op_type == "LambdaOp":
            leaf = field.rsplit(".", 1)[-1]
            parts.append(f"LambdaOp '{op_id}': {leaf}: {message}")
            continue
        parts.append(f"{field}: {message}" if field else message)
    return "; ".join(dict.fromkeys(parts))
