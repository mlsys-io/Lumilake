"""Explicit semantic projection of a local model op to its fingerprint."""

from typing import Any

from lumilake_server.data_specs import ListData, LiteralColumn, NodeColumn
from lumilake_server.ops import LLMChatOp, LLMCompletionOp, LLMOp
from lumilake_server.runtime.memo import (
    MemoFingerprint,
    ReuseIneligible,
    semantic_digest,
)


def model_input_reason(op: LLMOp) -> ReuseIneligible | None:
    """Why ``op``'s model input shape is not supported, or ``None`` when flat."""
    if isinstance(op, LLMCompletionOp):
        return None
    if not isinstance(op, LLMChatOp):
        return ReuseIneligible.UNSUPPORTED
    spec = op.spec
    if spec.rowwise_template is None or spec.rowwise_messages is not None:
        return ReuseIneligible.UNSUPPORTED_INPUT
    if spec.return_history or spec.aggregate_table is not None:
        return ReuseIneligible.UNSUPPORTED_INPUT
    if not spec.rowwise_columns:
        return ReuseIneligible.UNSUPPORTED_INPUT
    for column in spec.rowwise_columns:
        if isinstance(column, LiteralColumn):
            if not isinstance(column.data, ListData) or column.data.grouped:
                return ReuseIneligible.UNSUPPORTED_INPUT
            if column.data.node is not None or column.data.path is not None:
                return ReuseIneligible.UNSUPPORTED_INPUT
        elif not isinstance(column, NodeColumn):
            return ReuseIneligible.UNSUPPORTED_INPUT
    return None


def _columns(op: LLMChatOp) -> list[dict[str, Any]]:
    """Ordered column bindings; upstream node ids normalize to slot positions."""
    slots: dict[str, int] = {}
    bindings: list[dict[str, Any]] = []
    for column in op.spec.rowwise_columns or []:
        if isinstance(column, LiteralColumn):
            bindings.append({"label": column.label, "binding": "literal"})
            continue
        assert isinstance(column, NodeColumn)
        slot = slots.setdefault(column.node, len(slots))
        bindings.append(
            {"label": column.label, "binding": f"slot:{slot}", "path": column.path}
        )
    return bindings


def _template(op: LLMOp) -> dict[str, Any]:
    if isinstance(op, LLMCompletionOp):
        return {"chat_template": False, "chat_template_kwargs": None}
    assert isinstance(op, LLMChatOp)
    return {
        "chat_template": True,
        "system_messages": list(op.spec.system_messages or []),
        "rowwise_template": op.spec.rowwise_template,
        "columns": _columns(op),
        "structural_outputs": op.spec.structural_outputs,
        "chat_template_kwargs": op.spec.config.chat_template_kwargs,
    }


def _sample_shape(op: LLMOp) -> str:
    if isinstance(op, LLMCompletionOp):
        return "completion"
    config = op.spec.config
    if config.n is not None and config.n > 1:
        return "rowwise_samples"
    return "rowwise"


def model_fingerprint(
    op: LLMOp, revision: str, runtime_version: str, image_digest: str
) -> MemoFingerprint:
    """The fingerprint of a local chat or completion op."""
    config = op.spec.config
    inference = dict(config.inference_spec())
    inference.pop("seed", None)
    fields = {
        "model": config.model,
        "revision": revision,
        "engine": config.engine_overlay(),
        "inference": inference,
        "template": _template(op),
        "sample_shape": _sample_shape(op),
        "output_enforcement": (
            config.output_enforcement_spec() if isinstance(op, LLMChatOp) else None
        ),
    }
    return MemoFingerprint(
        kind="model_op",
        runtime_version=runtime_version,
        image_digest=image_digest,
        semantic=semantic_digest(fields),
    )
