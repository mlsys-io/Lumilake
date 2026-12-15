"""Runtime ops and minimal workflow entries for tests."""

from collections.abc import Sequence
from typing import Any

from pydantic import TypeAdapter

from lumilake_server.data_specs import parse_data_spec
from lumilake_server.ops.entries import OpEntry
from lumilake_server.parser.constructs import DocumentOp, DocumentOpKind
from lumilake_server.runtime.runtime_ops import RuntimeOp

_ENTRY: TypeAdapter[OpEntry] = TypeAdapter(DocumentOpKind)


def runtime_op(
    node_id: str,
    task_type: str,
    backend: str,
    model: str,
    data_spec: dict[str, Any],
    model_spec: dict[str, Any],
    inference_spec: dict[str, Any],
    **fields: Any,
) -> RuntimeOp:
    """A runtime op whose ``data_spec`` is parsed from its dict."""
    spec = parse_data_spec(task_type, data_spec)
    return RuntimeOp(
        node_id=node_id,
        task_type=task_type,
        backend=backend,
        model=model,
        data_spec=spec,
        model_spec=model_spec,
        inference_spec=inference_spec,
        **fields,
    )


def python_op(
    node_id: str, *reads: str, spec: dict[str, Any] | None = None, **fields: Any
) -> RuntimeOp:
    """A standalone python step reading ``reads``, with fusion's default fields."""
    step: dict[str, Any] = {
        "code": "def f(x):\n    return x",
        "fn_name": "f",
        "timeout_omitted": True,
        "plan": [{"kind": "stage", "node": r} for r in reads],
    }
    step.update(spec or {})
    fields.setdefault("dependencies", reads)
    return runtime_op(node_id, "python", "python", "", step, {}, {}, **fields)


def llm_config(op_id: str) -> OpEntry:
    """A minimal chat op entry for a forward-reference test."""
    return _ENTRY.validate_python(
        {
            "id": op_id,
            "op": "LLMChatOp",
            "inputs": [],
            "config": {"model": "m"},
            "messages": [{"role": "user", "content": "x"}],
        }
    )


def sql_config(op_id: str) -> OpEntry:
    """A minimal one-row SQL retrieval entry for a forward-reference test."""
    return _ENTRY.validate_python(
        {
            "id": op_id,
            "op": "DataRetrievalOp",
            "inputs": [],
            "data_spec": {"type": "lumid", "mode": "sql", "rows": "one"},
        }
    )


def plan_ops(ops: Sequence[dict[str, Any]]) -> list[DocumentOp]:
    """The plan ops a round emits, validated into the typed union."""
    return [_ENTRY.validate_python(op) for op in ops]
