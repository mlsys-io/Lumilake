"""``RepeatOp`` unrolling through the YAML parser and the graph build."""

import json

import pytest
import yaml

from lumilake_server.data_specs import NodeColumn
from lumilake_server.dynamic.convergent import (
    build_convergent_graph,
    validate_convergent,
)
from lumilake_server.graphs import Graph
from lumilake_server.ops import JoinOp, LambdaOp, LLMChatOp
from lumilake_server.ops.entries import ChatOpEntry, MessageOpEntry, OpEntry
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.common import ParsedGraph
from lumilake_server.parser.keyed_seed import (
    SAMPLE_FN_NAME,
    SEED_FN_NAME,
    SEED_MODULUS,
    keyed_seed,
)
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.utils import lambda_runtime
from tests.support.seeds import documented_seed

_HEADER = "name: repeat\ninputs:\n  Start: ['seed']\n"
_OUTPUT = "outputs:\n  - name: result\n    ref: R\n"
_STEP = (
    "{{id: {id}, op: LambdaOp, inputs: {inputs}, fn_name: f, "
    "code: 'def f(x): return x'}}"
)
_JOIN = "      - {id: G, op: JoinOp, inputs: [$in, Status.fail, Answer], by: u}\n"


def _router(source: str, at: str = "      ", router_id: str = "Status") -> str:
    return (
        f"{at}- {{id: {router_id}, op: RouterOp, inputs: [{source}], path: text, "
        "default_branch: ok, rules: [{branch: fail, match: contains, value: x}]}\n"
    )


def _chat(chat_id: str, source: str, indent: str = "      ") -> str:
    return (
        f"{indent}- {{id: {chat_id}, op: LLMChatOp, inputs: [{source}], config:"
        f" {{model: m}}, messages: [{{role: user, content: x}}], rowwise_template: x,"
        f" rowwise_columns: [{{label: p, node: {source}}}]}}\n"
    )


_KEYED = _chat("Ask", "$in").replace(
    " rowwise_columns:",
    " rowwise_seed: {key: {node: $in, path: items.output.value}}, rowwise_columns:",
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


def test_a_repeat_reads_a_router_branch_outside_it_beside_its_own_branch() -> None:
    body = _router("$in") + _chat("Answer", "Status.fail") + _JOIN
    gate = _router("Start", "  ", "Gate")
    graph = _graph(gate + _repeat("3", "Gate.fail", "G", body), _OUTPUT)
    typed = Graph.from_entries(graph)
    routed = [op for op in typed.iter_ops(LambdaOp) if op.spec.fn_name == "route_fail"]
    fails, chats, joins = (
        routed[1:],
        list(typed.iter_ops(LLMChatOp)),
        list(typed.iter_ops(JoinOp)),
    )
    assert (len(fails), len(chats), len(joins)) == (3, 3, 3)
    nodes = [
        column.node
        for op in chats
        for column in (op.spec.rowwise_columns or [])
        if isinstance(column, NodeColumn)
    ]
    assert nodes == [fail.id for fail in fails]
    source = [routed[0].id, *(join.id for join in joins[:-1])]
    expect = [
        [head, fail.id, chat.id] for head, fail, chat in zip(source, fails, chats)
    ]
    assert [[input_op.id for input_op in join.inputs] for join in joins] == expect


def test_a_body_seed_draws_apart_per_iteration() -> None:
    """Two iterations of one body draw different sampling seeds."""
    step = _chat("Ask", "$in").replace("model: m}", "model: m, seed: 7}")
    graph = _graph(_repeat("2", "Start", "Ask", step))
    literal = [
        op.spec.config.seed for op in Graph.from_entries(graph).iter_ops(LLMChatOp)
    ]
    assert literal == [keyed_seed(7, "Ask", 1, ""), keyed_seed(7, "Ask", 2, "")]
    assert literal[0] != literal[1]
    assert all(seed is not None and seed < SEED_MODULUS for seed in literal)


def _body_keyed_draws(fn: str = SEED_FN_NAME) -> list[str]:
    keyed = (
        _KEYED if fn == SEED_FN_NAME else _KEYED.replace("model: m}", "model: m, n: 2}")
    )
    seeded = parse_yaml_payload(
        f"{_HEADER}ops:\n{_repeat('2', 'Start', 'Ask', keyed)}"
    )["repeat"]
    return [
        op.spec.code
        for op in Graph.from_entries(seeded).iter_ops(LambdaOp)
        if op.spec.fn_name == fn
    ]


def test_a_body_keyed_seed_draws_apart_per_iteration() -> None:
    draws = _body_keyed_draws()
    drawn = [
        lambda_runtime.materialize(code, SEED_FN_NAME)((json.dumps({"value": "k"}),))
        for code in draws
    ]
    assert drawn == [
        documented_seed(["k"], seed=0, op_id="Ask", round_number=iteration)[0]
        for iteration in (1, 2)
    ]
    assert drawn[0] != drawn[1]
    fan = _body_keyed_draws(SAMPLE_FN_NAME)
    per_iteration = [
        [
            item["__seed"]
            for item in lambda_runtime.materialize(code, SAMPLE_FN_NAME)(
                (json.dumps({"value": "k"}),)
            )
        ]
        for code in fan
    ]
    assert per_iteration == [
        documented_seed(["k"], seed=0, op_id="Ask", round_number=iteration, samples=2)
        for iteration in (1, 2)
    ]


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
        pytest.param(
            _repeat(body="      - {id: Inner, op: RepeatOp}\n"),
            "may not hold a 'RepeatOp'",
        ),
        pytest.param(
            _repeat(body=_router("$in").replace("match: contains", "match: nope")),
            "rules\\[0\\].match: Input should be 'contains', 'equals' or 'empty'",
        ),
        pytest.param(
            _repeat(body=_op("A.B", "[$in]", "      ")), "may not contain '.'"
        ),
        pytest.param(_repeat(output="Missing"), "is not one of its body ids"),
        pytest.param(_repeat(output="Status", body=_router("$in")), "is a body router"),
        pytest.param(_router("Start", router_id="a.b"), "underscores"),
        pytest.param(
            _repeat(
                output="Ask",
                body="      - {id: Ask, op: LLMChatOp, inputs: [$in], config: {model:"
                " m, seed: x}, messages: [{role: user, content: x}]}\n",
            ),
            "config.seed: Input should be a valid integer",
        ),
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
            _repeat(output="B", body=_router("$in") + _op("B", "[$in]", "      "))
            + _op("After", "[Status.fail]"),
            "a body id of 'R'",
        ),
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


def test_convergent_body_literals_stay_text_while_references_bind() -> None:
    payload = yaml.safe_load("""
name: demo
inputs:
  State: ["seed"]
ops:
  - {id: Prep, op: LambdaOp, mode: list, inputs: [State], fn_name: prep,
     code: 'def prep(x): return x'}
  - id: R
    op: RepeatOp
    times: 2
    input: Prep
    output: Step
    until_settled: {row_key: node_id, active: touched, settled: accepted}
    body:
      - {id: Step, op: LambdaOp, inputs: [$in], fn_name: step,
         code: 'def step(x): return x'}
      - id: Ask
        op: LLMChatOp
        inputs: [Step]
        config: {model: "Step"}
        messages:
          - {role: system, content: "Step"}
          - {role: user, content: "Step is a literal"}
        rowwise_template: "Step"
        rowwise_columns: [{label: "Step", node: Step, path: items.output}]
outputs:
  - {name: result, ref: R}
""")
    wf = read_workflow({**payload, "inputs": {"State": ["seed"]}})
    plan = validate_convergent(wf.ops, wf.inputs, wf.outputs, wf.seed)
    assert plan is not None
    graph, _ = build_convergent_graph(
        plan, iteration=1, graph_name="demo", inputs={"State": ["seed"]}
    )
    step = next(
        op for op in graph.ops.values() if op.id.startswith("lambda_demo_R_1_Step_")
    )
    ask = next(
        op
        for op in graph.ops.values()
        if op.op == "LLMChatOp" and op.id.startswith("llm_demo_R_1_Ask_")
    )
    assert isinstance(ask, ChatOpEntry)
    message = graph.ops[ask.messages]
    assert isinstance(message, MessageOpEntry)
    contents = [dict(m)["content"] for m in message.messages]
    assert ask.config.model == "Step"
    assert ask.rowwise_template == "Step"
    assert ask.rowwise_columns is not None
    assert ask.rowwise_columns[0].label == "Step"
    assert ask.rowwise_columns[0].node == step.id
    assert contents[0] == step.id
    assert contents[1] == "Step is a literal"
