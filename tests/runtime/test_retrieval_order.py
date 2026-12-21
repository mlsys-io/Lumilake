"""The SQL row-order rule at submit and the `rows` bounds at run time."""

import pytest
from flowmesh.models.result import DataRetrievalItem, DataRetrievalResult

from lumilake_server.data_specs import RetrievalData
from lumilake_server.dynamic.driver import DriverProtocolError, validate_library
from lumilake_server.dynamic.library import read_library
from lumilake_server.graphs import Graph
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.utils.retrieval_spec import RetrievalSpec

pytestmark = pytest.mark.usefixtures("lumid_envs")


def _graph(
    template: str,
    extra: str = "",
    ops: str = "",
    inputs: str = "[Stock]",
    param: str = 'node: "Stock"',
) -> Graph:
    template = template.replace("\n", "\\n")
    doc = (
        f'name: order\ninputs:\n  Stock: [NVDA]\nops:\n{ops}  - id: "Retrieve"\n    op:'
        f" DataRetrievalOp\n    inputs: {inputs}\n    data_spec:\n      type: lumid\n"
        f'      mode: sql\n{extra}      template: "{template}"\n      params:\n'
        f"        - label: symbol\n          {param}\n"
    )
    return Graph.from_entries(parse_yaml_payload(doc)["order"])


@pytest.mark.parametrize(
    ("template", "accepted"),
    [
        ("SELECT a FROM t ORDER BY a", True),
        ("WITH c AS (SELECT a FROM t ORDER BY a) SELECT a FROM c ORDER BY a", True),
        ("SELECT a FROM t UNION SELECT b FROM u ORDER BY 1", True),
        ("SELECT a FROM t WHERE b = 1 ORDER\n  BY a", True),
        ("(SELECT a FROM t ORDER BY a);", True),
        ("((SELECT a FROM t ORDER BY a))", True),
        ("SELECT a FROM t ORDER BY a; -- latest first", True),
        ("SELECT a FROM t", False),
        ("SELECT * FROM (SELECT a FROM t ORDER BY a) x", False),
        ("SELECT row_number() OVER (ORDER BY a) FROM t", False),
    ],
)
def test_only_a_top_level_order_counts(template: str, accepted: bool) -> None:
    if accepted:
        _graph(template)
        return
    with pytest.raises(ValueError, match="top-level ORDER BY"):
        _graph(template)


def test_a_yaml_retrieval_refusal_names_the_id_the_document_wrote() -> None:
    # The rule runs in the document's one validation, naming the authored id.
    with pytest.raises(ValueError, match=r"DataRetrievalOp 'Retrieve': data_spec:"):
        _graph("SELECT a FROM t")


def test_the_refusals_name_the_library_entry_and_the_field() -> None:
    spec = {"type": "lumid", "mode": "sql", "template": "SELECT 1"}
    with pytest.raises(DriverProtocolError, match="peers.*top-level ORDER BY"):
        validate_library({"peers": {"op": "DataRetrievalOp", "data_spec": spec}})
    with pytest.raises(ValueError, match="where: must be a mapping"):
        RetrievalSpec.load(3, "where")
    with pytest.raises(ValueError, match="where: type: Field required"):
        RetrievalSpec.load({"mode": "sql"}, "where")


def test_a_library_entry_naming_an_output_is_refused() -> None:
    with pytest.raises(DriverProtocolError, match="has unsupported op type 'OutputOp'"):
        validate_library({"out": {"op": "OutputOp"}})


@pytest.mark.parametrize(
    "template",
    [
        {"op": "DataOp", "data": ["x"]},
        {
            "op": "MessageOp",
            "messages": [{"role": "user", "content": "hi"}],
        },
        {
            "op": "LLMChatOp",
            "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "Rows"},
            ],
            "config": {"model": "m"},
        },
        {
            "op": "EmbeddingOp",
            "input": "Rows",
            "config": {"model": "BAAI/bge-small-en-v1.5"},
        },
        {
            "op": "FormatOp",
            "template": "{ref0}",
            "format_kwargs": {"ref0": "Rows"},
        },
        {"op": "ParseOp", "format": "json"},
        {
            "op": "LambdaOp",
            "mode": "list",
            "fn_name": "keep",
            "code": "def keep(c):\n    return c[0]\n",
        },
        {
            "op": "JoinOp",
            "inputs": ["Rows"],
            "by": "k",
            "attach": {},
        },
        {
            "op": "ClassificationOp",
            "query": "Rows",
            "candidates": ["a", "b"],
            "config": {"model": "m"},
        },
    ],
    ids=[
        "data",
        "message",
        "chat",
        "embedding",
        "format",
        "parse",
        "lambda",
        "join",
        "classification",
    ],
)
def test_a_library_template_takes_every_document_op_kind(template: dict) -> None:
    # Main accepts any supported op type in a library, in the document's syntax.
    entries = read_library({"T": template})
    entry = entries["T"].render("T", "T_r1", ["Rows"])
    assert entry.id == "T_r1"
    if isinstance(entry, RowRepeatOp):
        raise AssertionError("a library template may not be a keyed row repeat")
    assert entry.inputs == ["Rows"]


def test_a_library_refusal_prints_its_real_values() -> None:
    # Every piece of the message interpolates: the counts are the reference's.
    entries = read_library(
        {
            "T": {
                "op": "DataRetrievalOp",
                "data_spec": {
                    "type": "lumid",
                    "mode": "sql",
                    "rows": "one",
                    "template": "SELECT {a}",
                    "param_bindings": [{"label": "a", "input": 0}],
                },
            }
        }
    )
    with pytest.raises(
        ValueError, match=r"declares 1 param binding\(s\) but got 2 input\(s\)"
    ):
        entries["T"].render("T", "T_r1", ["x", "y"])


def test_a_library_chat_template_takes_the_document_syntax() -> None:
    entries = read_library(
        {
            "ask": {
                "op": "LLMChatOp",
                "messages": [{"role": "user", "content": "Rows"}],
                "config": {"model": "m"},
            }
        }
    )
    entry = entries["ask"].render("ask", "ask_r1", ["Rows"])
    assert entry.op == "LLMChatOp"


def test_rows_one_checks_its_bound() -> None:
    with pytest.raises(ValueError, match="rows: Input should be 'one' or 'table'"):
        _graph("SELECT a FROM t", "      rows: all\n")
    runtime = RuntimeGraphBuilder().build(
        _graph("SELECT a FROM t", "      rows: one\n").compile(Stock=["NVDA"])
    )
    (node_id,) = [
        nid for nid, n in runtime.nodes.items() if n.task_type == "data_retrieval"
    ]
    manager = FlowmeshRuntimeManager()
    items = [DataRetrievalItem(index=0, rows=1), DataRetrievalItem(index=3, rows=2)]
    with pytest.raises(RuntimeError, match=r"_Retrieve_.*\[3\] of this batch"):
        manager._assert_rows_one(runtime, node_id, DataRetrievalResult(items=items))
    manager._assert_rows_one(
        runtime, node_id, DataRetrievalResult(items=[DataRetrievalItem()])
    )


_SYMBOLS = (
    '  - id: "Symbols"\n    op: LambdaOp\n    mode: list\n    fn_name: symbols\n'
    '    code: |\n      def symbols(items):\n          return [{"s": "NVDA"}]\n'
)


@pytest.mark.parametrize(
    ("param", "skips"),
    [
        ('node: "Symbols"\n          path: "items.output.s"', True),
        ('node: "Stock"', False),
        ("data: {type: list, items: [a, b]}", False),
    ],
    ids=["upstream-node", "workflow-input", "literal"],
)
def test_the_skip_flag_follows_a_param_bound_to_an_upstream_node(
    param: str, skips: bool
) -> None:
    graph = _graph(
        "SELECT a FROM t WHERE b = {symbol} ORDER BY a",
        ops=_SYMBOLS,
        inputs="[Stock, Symbols]",
        param=param,
    )
    runtime = RuntimeGraphBuilder().build(graph.compile(Stock=["NVDA"]))
    (node,) = [n for n in runtime.nodes.values() if n.task_type == "data_retrieval"]

    assert node.skip_when_all_inputs_empty is skips
    if skips:
        assert isinstance(node.data_spec, RetrievalData)
        assert node.data_spec.params[0].path == "value.items.output.s"


@pytest.mark.parametrize("template", ["SELECT a FROM t", "SELECT a FROM t ORDER BY a"])
def test_rows_table_carries_the_whole_result(template: str) -> None:
    runtime = RuntimeGraphBuilder().build(
        _graph(template, "      rows: table\n").compile(Stock=["NVDA"])
    )
    (node,) = [n for n in runtime.nodes.values() if n.task_type == "data_retrieval"]
    declared = node.data_spec.model_dump(include={"rows", "require_non_empty_rows"})
    assert declared == {"rows": "table", "require_non_empty_rows": False}


def test_rows_table_refuses_a_position_inside_it() -> None:
    _reader_graph("items.table.close")
    with pytest.raises(ValueError, match="read the whole value or"):
        _reader_graph("items.table.0.close")


def test_rows_is_declared_only_on_a_sql_retrieval() -> None:
    with pytest.raises(ValueError, match="'rows' is declared only on a mode: sql"):
        _reader_graph("items.table", mode="s3")


def _reader_graph(path: str, mode: str = "sql") -> RuntimeGraph:
    doc = (
        'name: order\ninputs:\n  Stock: [NVDA]\nops:\n  - id: "Retrieve"\n    op:'
        " DataRetrievalOp\n    inputs: [Stock]\n    data_spec:\n      type: lumid\n    "
        f'  mode: {mode}\n      rows: table\n      template: "SELECT close FROM t"\n  -'
        ' id: "Read"\n    op: LLMChatOp\n    inputs: [Retrieve]\n    config: {model:'
        ' m}\n    messages: [{role: user, content: "close"}]\n    rowwise_template:'
        ' "Read {close}"\n    rowwise_columns: [{label: close, node: Retrieve, path:'
        f' "{path}"}}]\n'
    )
    graph = Graph.from_entries(parse_yaml_payload(doc)["order"])
    return RuntimeGraphBuilder().build(graph.compile(Stock=["NVDA"]))
