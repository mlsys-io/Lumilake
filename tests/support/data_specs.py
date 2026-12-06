"""Runtime ops and minimal op entries for tests, parsed from their data_specs."""

from typing import Any

from lumilake_server.data_specs import parse_data_spec
from lumilake_server.runtime.runtime_ops import RuntimeOp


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


def llm_config(op_id: str) -> dict:
    """A minimal chat op entry for a forward-reference test."""
    return {
        "id": op_id,
        "op": "LLMChatOp",
        "inputs": [],
        "prompt": {"template": "x", "format_kwargs": {}},
    }


def sql_config(op_id: str) -> dict:
    """A minimal one-row SQL retrieval entry for a forward-reference test."""
    return {
        "id": op_id,
        "op": "DataRetrievalOp",
        "inputs": [],
        "data_spec": {"type": "lumid", "mode": "sql", "rows": "one"},
    }
