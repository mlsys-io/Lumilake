from dataclasses import dataclass
from enum import Enum

from lumilake_server import paths
from lumilake_server.common import retrieval_items_path
from lumilake_server.data_specs import (
    ListData,
    LiteralColumn,
    NodeColumn,
    PythonMode,
)
from lumilake_server.ops import (
    DataOp,
    DataRetrievalOp,
    FormatOp,
    InputOp,
    LambdaOp,
    LLMOp,
    MessageOp,
    Op,
    ParseOp,
)
from lumilake_server.ops.embedding_ops import EmbeddingOp
from lumilake_server.ops.join_ops import JoinOp
from lumilake_server.ops.llm_ops import (
    ImageGenerationOp,
    LLMCompletionOp,
    LLMVisionOp,
    RowwiseChatOp,
)
from lumilake_server.ops.ops import RowShape
from lumilake_server.utils.retrieval_spec import ROWS_TABLE


def item_relative_path(path: str) -> str:
    """Strip the result-envelope prefix from an upstream output path, so a
    python step reads it inside the item list it already unwrapped."""
    dotted = paths.DotPath(path)
    for root in (paths.VALUE_ITEMS, paths.ITEMS):
        if dotted.is_relative_to(root) and dotted != root:
            return dotted.relative_to(root).as_dotted()
    return path


API_ROW_PATH = paths.ITEMS.rows.json.choices[0].message.content.as_dotted()
"""The content path of an API rowwise task's grouped result."""

API_ITEM_PATH = paths.JSON_PATH.choices[0].message.content.as_dotted()
"""The content path of a non-rows API task's result object."""


def _drills_index(declared: str, root: str) -> bool:
    """Whether a declared path reads a numeric position below the whole-result field."""
    try:
        path = paths.DotPath(declared)
    except ValueError:
        return False
    field = paths.DotPath(root).name
    field_position = next(
        (position for position, part in enumerate(path.parts) if part == field), None
    )
    if field_position is None:
        return False
    below = path.parts[field_position + 1 :]
    return any(isinstance(later, int) or str(later).isdigit() for later in below)


class OutputKind(Enum):
    """The envelope an op's consumers read, which fixes how a declared
    ``items.output`` path maps onto the runtime result."""

    DECLARED = "declared"
    FLATTENED = "flattened"
    API_ROW = "api_row"
    API_ITEM = "api_item"
    LIST_LAMBDA = "list_lambda"
    ROW_LAMBDA = "row_lambda"
    JOIN = "join"


_LAMBDA_KINDS = frozenset(
    {OutputKind.LIST_LAMBDA, OutputKind.ROW_LAMBDA, OutputKind.JOIN}
)


@dataclass(frozen=True, slots=True)
class OpOutput:
    """Where and how a consumer reads an upstream op's values; a ``row_count``
    of ``None`` is not knowable at build time, and a ``default_output_path`` of
    ``None`` means an OutputOp archives the result at its own item shape."""

    node: str
    path: str
    row_count: int | None
    default_output_path: str | None
    kind: OutputKind
    one_item_per_row: bool
    needs_flatten: bool
    whole_result: bool = False

    def refuse_position(self, declared: str, consumer: str) -> None:
        """Refuse a read of one position inside a whole-result value."""
        if not self.whole_result or not _drills_index(declared, self.path):
            return
        raise ValueError(
            f"{consumer} reads '{declared}' from op '{self.node}', which declares its"
            " whole result as one value; read the whole value or one of its columns"
            " instead."
        )

    def read(self, declared: str, consumer: str) -> str:
        """Map a declared ``items.output``-rooted read onto this output."""
        self.refuse_position(declared, consumer)
        if self.kind is OutputKind.DECLARED:
            return declared
        dotted = paths.DotPath(declared)
        if dotted == paths.WHOLE_OUTPUT:
            return self.path
        if dotted.is_relative_to(paths.WHOLE_OUTPUT) and self.kind not in (
            OutputKind.API_ROW,
            OutputKind.API_ITEM,
        ):
            if self.kind is OutputKind.ROW_LAMBDA:
                suffix = dotted.relative_to(paths.WHOLE_OUTPUT)
                return (paths.VALUE_ITEMS + paths.VALUE_FIELD + suffix).as_dotted()
            return (paths.VALUE_FIELD + dotted).as_dotted()
        raise ValueError(self._unreadable_message(declared, consumer))

    def read_value(self, declared: str, consumer: str) -> str:
        """``read`` for a consumer that needs the value unchanged."""
        full = self.read(declared, consumer)
        if self.kind is OutputKind.ROW_LAMBDA and full == self.path:
            return (paths.DotPath(self.path).parent + paths.VALUE_FIELD).as_dotted()
        return full

    def _unreadable_message(self, declared: str, consumer: str) -> str:
        head = f"{consumer} reads '{declared}' from"
        if self.kind is OutputKind.FLATTENED:
            return (
                f"{head} per-row VLM '{self.node}'; only '{paths.WHOLE_OUTPUT}' is "
                "supported."
            )
        noun = (
            "join"
            if self.kind is OutputKind.JOIN
            else "Lambda" if self.kind in _LAMBDA_KINDS else "API upstream"
        )
        return (
            f"{head} {noun} '{self.node}'; only '{paths.WHOLE_OUTPUT}' (the whole "
            "output) is supported."
        )


def is_api_task(op: Op) -> bool:
    """Whether an LLM op dispatches as an API task rather than a VLM."""
    return (
        isinstance(op, LLMOp)
        and not isinstance(op, LLMVisionOp)
        and op.spec.config.api is not None
    )


_PER_ROW_LAMBDA_MODES = frozenset(
    {PythonMode.ROW, PythonMode.ALIGNED, PythonMode.LIST, PythonMode.EXPAND}
)
"""Lambda modes whose output holds one value item per emitted row; a reduce
Lambda emits one value per group instead."""


def emits_one_item_per_row(op: Op) -> bool:
    """Whether an op's result holds one value item per output row, so a
    ``node``/``path`` reference resolves to one value per row. A reduce Lambda
    emits one value per group, a row-templated chat groups its rows into one
    item per table, and a retrieval or join carries several values per item,
    so none of those is counted."""
    if isinstance(op, (LLMCompletionOp, ParseOp)):
        return True
    if isinstance(op, LambdaOp):
        return op.spec.mode in _PER_ROW_LAMBDA_MODES
    return (
        isinstance(op, RowwiseChatOp)
        and op.spec.rowwise_template is None
        and not is_api_task(op)
    )


def needs_flatten(op: Op) -> bool:
    """Whether a python step must flatten the op's grouped output to one value
    per row. A per-row VLM's regroup step already emits one list per group."""
    return (
        isinstance(op, RowwiseChatOp)
        and not isinstance(op, LLMVisionOp)
        and op.row_shape is RowShape.GROUPED
    )


def op_output(
    op: Op,
    flattened_vlm_ids: set[str],
    memoized: set[str],
    inputs_dict: dict[str, list[str]],
    graph_dict: dict[str, Op],
) -> OpOutput:
    """Describe how a consumer reads ``op``'s values: the emitting node, the
    envelope path, the row count, and what an OutputOp archives."""
    if op.id in flattened_vlm_ids:
        kind = OutputKind.FLATTENED
    elif op.id in memoized:
        kind = OutputKind.LIST_LAMBDA
    elif is_api_task(op):
        rowwise = isinstance(op, RowwiseChatOp) and op.spec.rowwise_template is not None
        kind = OutputKind.API_ROW if rowwise else OutputKind.API_ITEM
    elif isinstance(op, LambdaOp):
        kind = (
            OutputKind.LIST_LAMBDA
            if op.spec.mode is not PythonMode.ROW
            else OutputKind.ROW_LAMBDA
        )
    elif isinstance(op, JoinOp):
        # A join is enveloped like a list Lambda: one item per row.
        kind = OutputKind.JOIN
    elif isinstance(op, ParseOp):
        kind = OutputKind.ROW_LAMBDA
    else:
        kind = OutputKind.DECLARED
    default_path: str | None
    if isinstance(op, DataRetrievalOp):
        path = default_path = retrieval_items_path(op.spec.mode).as_dotted()
    elif op.result_path is not None:
        path = default_path = op.result_path
    elif kind is OutputKind.API_ROW:
        path = default_path = API_ROW_PATH
    elif kind is OutputKind.API_ITEM:
        path = default_path = API_ITEM_PATH
    else:
        path = (
            paths.WHOLE_OUTPUT.as_dotted()
            if kind is OutputKind.DECLARED
            else paths.VALUE_WHOLE_OUTPUT.as_dotted()
        )
        default_path = (
            paths.WHOLE_OUTPUT.as_dotted()
            if kind in (OutputKind.LIST_LAMBDA, OutputKind.JOIN)
            else None
        )
    return OpOutput(
        node=op.id,
        path=path,
        row_count=output_row_count(op, inputs_dict, graph_dict),
        default_output_path=default_path,
        kind=kind,
        one_item_per_row=emits_one_item_per_row(op),
        needs_flatten=needs_flatten(op),
        whole_result=(isinstance(op, DataRetrievalOp) and op.spec.rows == ROWS_TABLE),
    )


def output_row_count(
    op: Op,
    inputs_dict: dict[str, list[str]],
    graph_dict: dict[str, Op],
) -> int | None:
    """Static row count of an op's output, or ``None`` when not knowable at
    build time. A rowwise op's count comes from its ``rowwise_columns``."""
    if isinstance(op, InputOp):
        values = inputs_dict.get(op.spec.name)
        return len(values) if values is not None else None
    if isinstance(op, DataOp):
        return len(op.spec.data)
    row_source = op.row_source
    if row_source is not None:
        return output_row_count(row_source, inputs_dict, graph_dict)
    if isinstance(op, FormatOp) or (
        isinstance(op, LambdaOp)
        and op.spec.mode in (PythonMode.ROW, PythonMode.ALIGNED)
    ):
        return _max_known(
            [output_row_count(inp, inputs_dict, graph_dict) for inp in op.inputs]
        )
    if isinstance(op, (LLMCompletionOp, EmbeddingOp, ImageGenerationOp)):
        content = op.prompt if isinstance(op, LLMCompletionOp) else op.content
        return output_row_count(content, inputs_dict, graph_dict)
    if isinstance(op, RowwiseChatOp):
        return _llm_row_count(op, inputs_dict, graph_dict)
    return None


def column_row_count(
    column: LiteralColumn | NodeColumn,
    inputs_dict: dict[str, list[str]],
    graph_dict: dict[str, Op],
) -> int | None:
    """Static row count of one column, or ``None`` when not knowable at build time."""
    if isinstance(column, LiteralColumn):
        data = column.data
        items = data.items if isinstance(data, ListData) else None
        return len(items) if isinstance(items, list) else None
    upstream = graph_dict.get(column.node)
    if upstream is None:
        return None
    return output_row_count(upstream, inputs_dict, graph_dict)


def _llm_row_count(
    op: RowwiseChatOp,
    inputs_dict: dict[str, list[str]],
    graph_dict: dict[str, Op],
) -> int | None:
    """A rowwise LLM counts its ``rowwise_columns``; any other takes the widest
    row count of the ops its message chain binds."""
    if op.spec.rowwise_columns:
        return _max_known(
            [
                column_row_count(column, inputs_dict, graph_dict)
                for column in op.spec.rowwise_columns
            ]
        )
    messages = op.messages.resolved() if isinstance(op.messages, MessageOp) else []
    return _max_known(
        [
            output_row_count(message.content, inputs_dict, graph_dict)
            for message in messages
            if isinstance(message.content, Op)
        ]
    )


def _max_known(counts: list[int | None]) -> int | None:
    known = [count for count in counts if count is not None]
    return max(known) if known else None
