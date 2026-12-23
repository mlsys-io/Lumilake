"""Forwarding one document op's references across a dynamic round boundary."""

from collections.abc import Callable
from typing import Any

from lumilake_server.data_specs import (
    Column,
    ColumnTable,
    KeySeed,
    NodeColumn,
    NodeRead,
)
from lumilake_server.ops.entries import FormatOpEntry, RetrievalOpEntry
from lumilake_server.parser.constructs import (
    ChatDoc,
    CompletionDoc,
    DocumentOp,
    LambdaDoc,
    PromptSpec,
    VisionDoc,
)


def forward_document_op(
    op: DocumentOp,
    bind_implicit: Callable[..., str | None],
    bind_explicit: Callable[[str, str, str], tuple[str, str]],
    results: dict[str, list[dict[str, Any]]],
) -> DocumentOp:
    """One document op with its inputs and references rewritten."""
    consumer = op.id
    update: dict[str, Any] = {
        "inputs": [bind_implicit(ref, consumer) or ref for ref in op.inputs]
    }
    if isinstance(op, ChatDoc):
        if op.prompt is not None:
            update["prompt"] = _bind_prompt(op.prompt, consumer, bind_implicit)
        update["aggregate_table"] = _bind_table(
            op.aggregate_table, consumer, bind_explicit, results
        )
        update["rowwise_columns"] = _bind_table(
            op.rowwise_columns, consumer, bind_explicit, results
        )
        if isinstance(op.rowwise_seed, KeySeed):
            update["rowwise_seed"] = _bind_key(op.rowwise_seed, consumer, bind_implicit)
        elif op.rowwise_seed is not None:
            update["rowwise_seed"] = _bind_read(
                op.rowwise_seed, consumer, bind_explicit, results
            )
    elif isinstance(op, CompletionDoc):
        if isinstance(op.rowwise_seed, KeySeed):
            update["rowwise_seed"] = _bind_key(op.rowwise_seed, consumer, bind_implicit)
        elif isinstance(op.rowwise_seed, NodeRead):
            update["rowwise_seed"] = _bind_read(
                op.rowwise_seed, consumer, bind_explicit, results
            )
    elif isinstance(op, LambdaDoc) and isinstance(op.seed, KeySeed):
        update["seed"] = _bind_key(op.seed, consumer, bind_implicit)
    elif isinstance(op, VisionDoc):
        if op.prompt is not None:
            update["prompt"] = _bind_prompt(op.prompt, consumer, bind_implicit)
        update["rowwise_columns"] = _bind_table(
            op.rowwise_columns, consumer, bind_explicit, results
        )
        bind_implicit(op.image_source, consumer, image_source=True)
    elif isinstance(op, FormatOpEntry):
        update["format_kwargs"] = {
            key: bind_implicit(ref, consumer) or ref
            for key, ref in op.format_kwargs.items()
        }
    elif isinstance(op, RetrievalOpEntry):
        params = [
            _bind_column(param, consumer, bind_explicit, results)
            for param in op.data_spec.params
        ]
        update["data_spec"] = op.data_spec.model_copy(update={"params": params})
    return op.model_copy(update=update)


def _bind_key(
    seed: KeySeed, consumer: str, bind_implicit: Callable[..., str | None]
) -> KeySeed:
    """Forward a key form's key node when it is an earlier result."""
    node = bind_implicit(seed.key.node, consumer)
    if node is None:
        return seed
    return seed.model_copy(update={"key": seed.key.model_copy(update={"node": node})})


def _bind_prompt(
    prompt: PromptSpec, consumer: str, bind_implicit: Callable[..., str | None]
) -> PromptSpec:
    """A prompt template whose format kwargs are forwarded."""
    return prompt.model_copy(
        update={
            "format_kwargs": {
                key: bind_implicit(ref, consumer) or ref
                for key, ref in prompt.format_kwargs.items()
            }
        }
    )


def _bind_table(
    table: ColumnTable | None,
    consumer: str,
    bind_explicit: Callable[[str, str, str], tuple[str, str]],
    results: dict[str, list[dict[str, Any]]],
) -> ColumnTable | None:
    if table is None:
        return None
    return [
        (
            _bind_column(column, consumer, bind_explicit, results)
            if isinstance(column, NodeColumn)
            else column
        )
        for column in table
    ]


def _bind_column[ColT: Column](
    column: ColT,
    consumer: str,
    bind_explicit: Callable[[str, str, str], tuple[str, str]],
    results: dict[str, list[dict[str, Any]]],
) -> ColT:
    """Forward a column read whose node is an earlier result with a path."""
    if not column.path or column.node is None or column.node not in results:
        return column
    node, path = bind_explicit(column.node, column.path, consumer)
    return column.model_copy(update={"node": node, "path": path})


def _bind_read[ReadT: NodeRead](
    read: ReadT,
    consumer: str,
    bind_explicit: Callable[[str, str, str], tuple[str, str]],
    results: dict[str, list[dict[str, Any]]],
) -> ReadT:
    """Forward a ``(node, path)`` read whose node is an earlier result."""
    if not read.path or read.node not in results:
        return read
    node, path = bind_explicit(read.node, read.path, consumer)
    return read.model_copy(update={"node": node, "path": path})
