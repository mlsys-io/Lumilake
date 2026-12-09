"""``RepeatOp`` unrolling through the YAML parser and the graph build."""

import pytest

from lumilake_server.graphs import Graph
from lumilake_server.ops import LambdaOp
from lumilake_server.ops.entries import ChatOpEntry, MessageOpEntry, OpEntry
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.common import ParsedGraph

_HEADER = "name: repeat\ninputs:\n  Start: ['seed']\n"
_OUTPUT = "outputs:\n  - name: result\n    ref: R\n"
_STEP = (
    "{{id: {id}, op: LambdaOp, inputs: {inputs}, fn_name: f, "
    "code: 'def f(x): return x'}}"
)
_ROUTER = (
    "      - {id: First, op: RouterOp, inputs: [$in], path: text, "
    "default_branch: b, rules: [{branch: b, match: contains, value: x}]}\n"
)


def _op(step_id: str, inputs: str, indent: str = "  ") -> str:
    return f"{indent}- {_STEP.format(id=step_id, inputs=inputs)}\n"


def _repeat(
    times: str = "3",
    source: str = "Start",
    output: str = "Second",
    body: str | None = None,
    repeat_id: str = "R",
) -> str:
    if body is None:
        body = _op("First", "[$in]", "      ") + _op("Second", "[First]", "      ")
    return (
        f"  - id: {repeat_id}\n    op: RepeatOp\n    times: {times}\n"
        f"    input: {source}\n    output: {output}\n    body:\n{body}"
    )


def _graph(ops: str, outputs: str = "") -> ParsedGraph:
    return parse_yaml_payload(f"{_HEADER}ops:\n{ops}{outputs}")["repeat"]


def _named(graph: ParsedGraph, name: str) -> OpEntry:
    start = f"lambda_repeat_{name}_"
    return next(op for op in graph.ops.values() if op.id.startswith(start))


def _second(source: str, body: str = "") -> str:
    body = body or _op("A", f"[{source}]", "      ") + _op("B", "[A]", "      ")
    return _repeat("2", source, "B", body, "S")


def test_a_repeat_reads_another_by_its_last_output() -> None:
    chained = _graph(_repeat(times="2") + _second("R"), _OUTPUT.replace("R", "S"))
    last_of_r = _named(chained, "R_2_Second").id
    assert _named(chained, "S_1_A").inputs == [last_of_r]
    output = next(op for op in chained.ops.values() if op.op == "OutputOp")
    assert output.inputs == [_named(chained, "S_2_B").id]
    body = _op("A", "[R]", "      ") + _op("B", "[A]", "      ")
    in_body = _graph(_repeat(times="2") + _second("Start", body))
    assert _named(in_body, "S_1_A").inputs == [_named(in_body, "R_2_Second").id]


def test_a_message_starting_with_a_body_id_is_read_as_text() -> None:
    body = _op("Step", "[$in]", "      ")
    chat = "  - {id: Ask, op: LLMChatOp, inputs: [Start], config: {model: m},"
    chat += " messages: [{role: user, content: 'Step. Then rewrite it.'}]}\n"
    graph = _graph(_repeat(output="Step", body=body) + chat)
    chat_op = next(op for op in graph.ops.values() if op.op == "LLMChatOp")
    assert isinstance(chat_op, ChatOpEntry)
    message_op = graph.ops[chat_op.messages]
    assert isinstance(message_op, MessageOpEntry)
    assert [dict(m) for m in message_op.messages] == [
        {"role": "user", "content": "Step. Then rewrite it."}
    ]


def test_a_two_op_body_runs_three_times_with_each_iteration_feeding_the_next() -> None:
    graph = _graph(_repeat(), _OUTPUT)
    lambdas = sorted(
        (op for op in graph.ops.values() if op.op == "LambdaOp"),
        key=lambda op: op.id.removeprefix("lambda_repeat_"),
    )
    source = next(op.id for op in graph.ops.values() if op.op == "InputOp")
    assert lambdas[0].inputs == [source]
    assert [op.inputs for op in lambdas[1:]] == [[p.id] for p in lambdas[:-1]]
    output = next(op for op in graph.ops.values() if op.op == "OutputOp")
    assert output.inputs == [lambdas[-1].id]
    compiled = Graph.from_entries(graph).compile(Start=["seed"])
    assert len(list(compiled.iter_ops(LambdaOp))) == 6


@pytest.mark.parametrize(
    ("ops", "message"),
    [
        pytest.param(_repeat(times="0"), "positive integer"),
        pytest.param(_repeat(times="1000"), "over the limit of 1000"),
        pytest.param(
            _repeat().replace("    times:", "    steps: 3\n    times:"),
            "steps: Extra inputs are not permitted",
        ),
        pytest.param(_repeat(body="      - [First]\n"), "must be a mapping"),
        pytest.param(
            _repeat().replace("  - id: R\n", "  - op: RepeatOp\n"), "missing 'id'"
        ),
        pytest.param(_repeat(body=""), "must be a non-empty list"),
        pytest.param(_repeat(body=_ROUTER), "may not hold a 'RouterOp'"),
        pytest.param(
            _repeat(body=_op("A.B", "[$in]", "      ")), "may not contain '.'"
        ),
        pytest.param(_repeat(output="Missing"), "is not one of its body ids"),
        pytest.param(_repeat(source="Nowhere"), "is unknown"),
        pytest.param(_repeat(source=""), "input: must be a non-empty string"),
        pytest.param(_repeat(source="$in"), r"\$in"),
        pytest.param(_repeat() + _op("R", "[Start]"), "duplicate id 'R'"),
        pytest.param(
            _op("First", "[Start]") + _repeat(), "collides with an id outside"
        ),
        pytest.param(_op("After", "[$in]") + _repeat(), r"may not read '\$in'"),
        pytest.param(_repeat() + _op("After", "[Second]"), r"a body id of 'R'"),
        pytest.param(
            _repeat(
                body=_op("First", "[R]", "      ") + _op("Second", "[First]", "      ")
            ),
            "body reads its own id",
        ),
        pytest.param(
            _repeat(source="S") + _second("R"),
            "cycle detected",
        ),
    ],
)
def test_a_repeat_that_cannot_be_unrolled_is_refused(ops: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _graph(ops)
