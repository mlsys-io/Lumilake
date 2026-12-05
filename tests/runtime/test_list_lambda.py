import textwrap
from typing import Any

import pytest
from support.retrieval import retrieval_op

from lumilake import envs
from lumilake_server.common import ApiConfig, GenerationConfig
from lumilake_server.data_specs import build_column_table
from lumilake_server.graphs import Graph
from lumilake_server.ops import (
    LambdaOp,
    LambdaSpec,
    LLMChatOp,
    LLMVisionOp,
    OpMessage,
    PythonMode,
    _serialize_fn,
    as_output,
    data,
    input_placeholder,
)
from lumilake_server.parser.yaml_parser import parse_yaml_payload
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder

_LUMID_URL = "http://lumid-data"
_LUMID_TOKEN = "test-token"
_RUNTIME_TOKEN = "test" + "-pat"


@pytest.fixture(autouse=True)
def _lumid_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(envs, "LUMID_DATA_URL", _LUMID_URL)
    monkeypatch.setattr(envs, "LUMID_DATA_TOKEN", _LUMID_TOKEN)
    monkeypatch.setattr(envs, "RUNTIME_TOKEN", _RUNTIME_TOKEN)


def _build(yaml_text: str) -> RuntimeGraph:
    specs = parse_yaml_payload(yaml_text)
    spec = next(iter(specs.values()))
    compiled = Graph.from_json(spec["graph"]).compile(**spec["inputs"])
    return RuntimeGraphBuilder().build(compiled)


def _explode_fn(items: tuple[list[Any], ...]) -> list[dict[str, str]]:
    return [{"value": v} for v in items[0]]


def test_list_lambda_explodes_input_feeds_rowwise_llm() -> None:
    yaml_text = textwrap.dedent("""
        name: list_lambda_rowwise
        inputs:
          stock: ["NVDA", "AAPL"]
        ops:
          - id: explode
            op: LambdaOp
            inputs: [stock]
            fn_name: explode
            code: |
              def explode(items):
                  return [{"value": v} for v in items[0]]
            mode: list
          - id: summarize
            op: LLMChatOp
            inputs: [explode]
            messages:
              - role: user
                content: "hello"
            rowwise_template: "Summarize {value}"
            rowwise_columns:
              - { label: value, node: explode, path: "items.output.value" }
            config: { model: meta-llama/Llama-3.1-8B-Instruct }
        outputs:
          - { name: out, ref: summarize }
        """)
    runtime_graph = _build(yaml_text)

    explode_node = next(
        n for n in runtime_graph.nodes.values() if n.task_type == "python"
    )
    assert explode_node.data_spec.model_dump(exclude_none=True)["mode"] == "list"
    assert explode_node.data_spec.model_dump(exclude_none=True)["plan"] == [
        {"kind": "literal", "values": ["NVDA", "AAPL"]}
    ]

    summarize_node = next(
        n
        for n in runtime_graph.nodes.values()
        if n.task_type == "inference"
        and "columns" in n.data_spec.model_dump(exclude_none=True)
    )
    assert explode_node.node_id in summarize_node.dependencies
    columns = summarize_node.data_spec.model_dump(exclude_none=True)["columns"]
    assert {
        "label": "value",
        "node": explode_node.node_id,
        "path": "value.items.output.value",
    } in columns


def test_list_lambda_groups_then_collapses() -> None:
    yaml_text = textwrap.dedent("""
        name: list_lambda_groups_collapse
        inputs:
          stock: ["NVDA", "AAPL"]
        ops:
          - id: group
            op: LambdaOp
            inputs: [stock]
            fn_name: group
            code: |
              def group(items):
                  return [[{"value": v}] for v in items[0]]
            mode: list
          - id: summarize
            op: LLMChatOp
            inputs: [group]
            messages:
              - role: user
                content: "hello"
            rowwise_template: "Summarize {value}"
            rowwise_columns:
              - { label: value, node: group, path: "items.output.value" }
            config: { model: meta-llama/Llama-3.1-8B-Instruct }
          - id: collapse
            op: LambdaOp
            inputs: [summarize]
            fn_name: collapse
            code: |
              def collapse(items):
                  return [{"summary": items[0]}]
            mode: list
        outputs:
          - { name: out, ref: collapse }
        """)
    runtime_graph = _build(yaml_text)

    python_nodes = [n for n in runtime_graph.nodes.values() if n.task_type == "python"]
    assert len(python_nodes) == 2
    group_node = next(
        n
        for n in python_nodes
        if n.data_spec.model_dump(exclude_none=True)["plan"]
        == [{"kind": "literal", "values": ["NVDA", "AAPL"]}]
    )
    collapse_node = next(n for n in python_nodes if n is not group_node)
    summarize_node = next(
        n
        for n in runtime_graph.nodes.values()
        if n.task_type == "inference"
        and "columns" in n.data_spec.model_dump(exclude_none=True)
    )
    (collapse_plan,) = collapse_node.data_spec.model_dump(exclude_none=True)["plan"]
    assert collapse_plan == {
        "kind": "stage",
        "node": summarize_node.node_id,
        "flatten": True,
    }
    assert summarize_node.node_id in collapse_node.dependencies
    assert collapse_node.node_id in runtime_graph.output_node_map


def test_list_lambda_as_workflow_output() -> None:
    yaml_text = textwrap.dedent("""
        name: list_lambda_output
        inputs:
          stock: ["NVDA", "AAPL"]
        ops:
          - id: explode
            op: LambdaOp
            inputs: [stock]
            fn_name: explode
            code: |
              def explode(items):
                  return [{"value": v} for v in items[0]]
            mode: list
        outputs:
          - { name: out, ref: explode }
        """)
    runtime_graph = _build(yaml_text)

    (explode_node,) = [
        n for n in runtime_graph.nodes.values() if n.task_type == "python"
    ]
    assert explode_node.data_spec.model_dump(exclude_none=True)["mode"] == "list"
    assert explode_node.node_id in runtime_graph.output_node_map
    assert runtime_graph.output_paths[explode_node.node_id] == "items.output"


def test_list_lambda_in_message_chain_raises() -> None:
    yaml_text = textwrap.dedent("""
        name: list_lambda_in_chain
        inputs:
          stock: ["NVDA"]
        ops:
          - id: explode
            op: LambdaOp
            inputs: [stock]
            fn_name: explode
            code: |
              def explode(items):
                  return [{"value": v} for v in items[0]]
            mode: list
          - id: summarize
            op: LLMChatOp
            inputs: [explode]
            messages:
              - role: user
                content: explode
            config: { model: meta-llama/Llama-3.1-8B-Instruct }
        outputs:
          - { name: out, ref: summarize }
        """)
    with pytest.raises(ValueError, match="node column"):
        _build(yaml_text)


def test_per_row_lambda_behaviour_unchanged() -> None:
    yaml_text = textwrap.dedent("""
        name: per_row_lambda
        inputs:
          stock: ["NVDA"]
        ops:
          - id: tag
            op: LambdaOp
            inputs: [stock]
            fn_name: tag
            code: |
              def tag(items):
                  return "tagged:" + items[0]
          - id: summarize
            op: LLMChatOp
            inputs: [tag]
            messages:
              - role: user
                content: tag
            config: { model: meta-llama/Llama-3.1-8B-Instruct }
        outputs:
          - { name: out, ref: summarize }
        """)
    runtime_graph = _build(yaml_text)

    assert not any(n.task_type == "echo" for n in runtime_graph.nodes.values())
    assert not any(n.task_type == "python" for n in runtime_graph.nodes.values())
    summarize_node = next(
        n for n in runtime_graph.nodes.values() if n.task_type == "inference"
    )
    template = summarize_node.data_spec.model_dump(exclude_none=True)["template"]
    steps = template["options"]["format"]["steps"]
    assert any(step.get("function") is not None for step in steps)


def test_list_lambda_over_llm_output_feeds_rowwise_llm() -> None:
    yaml_text = textwrap.dedent("""
        name: list_lambda_over_llm
        inputs:
          stock: ["NVDA"]
        ops:
          - id: extract
            op: LLMChatOp
            inputs: [stock]
            messages:
              - role: user
                content: "extract text"
            config: { model: meta-llama/Llama-3.1-8B-Instruct }
          - id: explode
            op: LambdaOp
            inputs: [extract]
            fn_name: explode
            code: |
              def explode(items):
                  return [{"value": v} for v in items[0]]
            mode: list
          - id: summarize
            op: LLMChatOp
            inputs: [explode]
            messages:
              - role: user
                content: "hello"
            rowwise_template: "Summarize {value}"
            rowwise_columns:
              - { label: value, node: explode, path: "items.output.value" }
            config: { model: meta-llama/Llama-3.1-8B-Instruct }
        outputs:
          - { name: out, ref: summarize }
        """)
    runtime_graph = _build(yaml_text)

    explode_node = next(
        n for n in runtime_graph.nodes.values() if n.task_type == "python"
    )
    assert explode_node.data_spec.model_dump(exclude_none=True)["mode"] == "list"
    extract_node = next(
        n
        for n in runtime_graph.nodes.values()
        if n.task_type == "inference"
        and "columns" not in n.data_spec.model_dump(exclude_none=True)
    )
    (extract_plan,) = explode_node.data_spec.model_dump(exclude_none=True)["plan"]
    assert extract_plan == {"kind": "stage", "node": extract_node.node_id}
    assert extract_node.node_id in explode_node.dependencies

    summarize_node = next(
        n
        for n in runtime_graph.nodes.values()
        if n.task_type == "inference"
        and "columns" in n.data_spec.model_dump(exclude_none=True)
    )
    assert explode_node.node_id in summarize_node.dependencies
    columns = summarize_node.data_spec.model_dump(exclude_none=True)["columns"]
    assert {
        "label": "value",
        "node": explode_node.node_id,
        "path": "value.items.output.value",
    } in columns

    order = {node_id: idx for idx, node_id in enumerate(runtime_graph.node_order)}
    assert order[extract_node.node_id] < order[explode_node.node_id]
    assert order[explode_node.node_id] < order[summarize_node.node_id]


def test_list_lambda_over_rowwise_llm_flattens_grouped_item() -> None:
    """A list-mode Lambda reading a rowwise LLM must mark the plan entry
    ``flatten`` so the python step expands the grouped item back to one value
    per row (instead of handing the list-mode Lambda a single grouped element)."""
    stock = input_placeholder("Stock")
    shout = LambdaOp(
        [stock],
        lambda inputs: str(inputs[0]).upper(),
        spec=LambdaSpec(
            fn_name="<lambda>",
            code=_serialize_fn(lambda inputs: str(inputs[0]).upper()),
        ),
    )
    reply = LLMChatOp(
        [OpMessage(role="user", content="Reply {r}")],
        config=GenerationConfig(model="meta-llama/Llama-3.1-8B-Instruct"),
        rowwise_template="Reply {r}",
        rowwise_columns=build_column_table(
            [{"label": "r", "node": shout.id, "path": "items.output"}],
            "rowwise_columns",
        ),
    )
    reply.inputs.append(shout)
    tally = LambdaOp(
        [reply],
        lambda items: [{"n": len(items[0])}],
        spec=LambdaSpec(
            fn_name="<lambda>",
            code=_serialize_fn(lambda items: [{"n": len(items[0])}]),
            mode=PythonMode.LIST,
        ),
    )
    output = as_output("out", tally)
    compiled = Graph.from_ops([output]).compile(Stock=["NVDA", "AAPL", "MSFT"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)

    tally_node = next(
        n for n in runtime_graph.nodes.values() if n.task_type == "python"
    )
    assert tally_node.data_spec.model_dump(exclude_none=True)["mode"] == "list"
    reply_node = next(
        n
        for n in runtime_graph.nodes.values()
        if n.task_type == "inference"
        and "columns" in n.data_spec.model_dump(exclude_none=True)
    )
    (reply_plan,) = tally_node.data_spec.model_dump(exclude_none=True)["plan"]
    assert reply_plan == {
        "kind": "stage",
        "node": reply_node.node_id,
        "flatten": True,
    }
    assert reply_node.node_id in tally_node.dependencies


def test_list_lambda_over_rowwise_vlm_does_not_flatten() -> None:
    """A list-mode Lambda reading a rowwise VLM must not mark the plan entry
    ``flatten``: the VLM's regroup step already emits one output list per source
    symbol, and flattening would expand image-level values into per-image rows."""
    stock = input_placeholder("Stock")
    news_s3 = retrieval_op(
        data_spec={
            "type": "lumid",
            "mode": "s3",
            "template": "example-data/news/images/{symbol}.png",
            "params": [{"name": "symbol", "node": stock.id}],
        },
        inputs=[stock],
    )
    vision = LLMVisionOp(
        [OpMessage(role="user", content="ignored")],
        image_source=news_s3.id,
        image_source_op=news_s3,
        config=GenerationConfig(model="llava-hf/llava-1.5-7b-hf"),
        rowwise_template="Summarize {Stock}.",
        rowwise_columns=build_column_table(
            [
                {"label": "Stock", "data": {"type": "list", "items": ["NVDA"]}},
            ],
            "rowwise_columns",
        ),
    )
    tally = LambdaOp(
        [vision],
        lambda items: [{"n": len(items[0])}],
        spec=LambdaSpec(
            fn_name="<lambda>",
            code=_serialize_fn(lambda items: [{"n": len(items[0])}]),
            mode=PythonMode.LIST,
        ),
    )
    output = as_output("out", tally)
    compiled = Graph.from_ops([output]).compile(Stock=["NVDA"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)

    tally_node = runtime_graph.nodes[tally.id]
    assert tally_node.data_spec.model_dump(exclude_none=True)["mode"] == "list"
    (vision_plan,) = tally_node.data_spec.model_dump(exclude_none=True)["plan"]
    assert vision_plan == {"kind": "stage", "node": vision.id}


def test_list_lambda_data_op_input_compiles() -> None:
    constant = data(["NVDA", "AAPL"])
    explode = LambdaOp(
        [constant],
        _explode_fn,
        spec=LambdaSpec(
            fn_name=_explode_fn.__name__,
            code=_serialize_fn(_explode_fn),
            mode=PythonMode.LIST,
        ),
    )
    output = as_output("out", explode)
    compiled = Graph.from_ops([output]).compile()

    runtime_graph = RuntimeGraphBuilder().build(compiled)

    (explode_node,) = [
        n for n in runtime_graph.nodes.values() if n.task_type == "python"
    ]
    assert explode_node.data_spec.model_dump(exclude_none=True)["plan"] == [
        {"kind": "literal", "values": ["NVDA", "AAPL"]}
    ]


def test_list_lambda_accepts_retrieval_input_feeding_llm() -> None:
    """A list-mode Lambda reading [row-wise LLM, DataRetrievalOp] that feeds an
    LLM must compile, with a stage entry for the retrieval (one element per
    retrieval item) alongside the LLM entry, matching the standalone path."""
    stock = input_placeholder("Stock")
    retrieval = retrieval_op(
        data_spec={
            "type": "lumid",
            "mode": "sql",
            "template": "SELECT * FROM news WHERE symbol = :symbol",
            "params": [{"name": "symbol", "node": stock.id}],
        },
        inputs=[stock],
    )
    judge = LLMChatOp(
        [OpMessage(role="user", content="Judge {r}")],
        config=GenerationConfig(model="meta-llama/Llama-3.1-8B-Instruct"),
        rowwise_template="Judge {r}",
        rowwise_columns=build_column_table(
            [{"label": "r", "node": retrieval.id, "path": "items.table"}],
            "rowwise_columns",
        ),
    )
    judge.inputs.append(retrieval)
    combine = LambdaOp(
        [judge, retrieval],
        lambda items: [{"n": len(items[0])}],
        spec=LambdaSpec(
            fn_name="<lambda>",
            code=_serialize_fn(lambda items: [{"n": len(items[0])}]),
            mode=PythonMode.LIST,
        ),
    )
    llm = LLMChatOp(
        [OpMessage(role="user", content="Summarize {c}")],
        config=GenerationConfig(model="meta-llama/Llama-3.1-8B-Instruct"),
        rowwise_template="Summarize {c}",
        rowwise_columns=build_column_table(
            [{"label": "c", "node": combine.id, "path": "items.output"}],
            "rowwise_columns",
        ),
    )
    llm.inputs.append(combine)
    output = as_output("result", llm)
    compiled = Graph.from_ops([output]).compile(Stock=["NVDA"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)

    combine_node = next(
        n for n in runtime_graph.nodes.values() if n.task_type == "python"
    )
    assert combine_node.data_spec.model_dump(exclude_none=True)["mode"] == "list"
    judge_node = next(
        n
        for n in runtime_graph.nodes.values()
        if n.task_type == "inference"
        and "columns" in n.data_spec.model_dump(exclude_none=True)
    )
    assert combine_node.data_spec.model_dump(exclude_none=True)["plan"] == [
        {"kind": "stage", "node": judge_node.node_id, "flatten": True},
        {"kind": "stage", "node": retrieval.id},
    ]
    assert judge_node.node_id in combine_node.dependencies
    assert retrieval.id in combine_node.dependencies

    llm_node = next(
        n
        for n in runtime_graph.nodes.values()
        if n.task_type == "inference"
        and "columns" in n.data_spec.model_dump(exclude_none=True)
        and combine_node.node_id in n.dependencies
    )
    assert combine_node.node_id in llm_node.dependencies

    order = {node_id: idx for idx, node_id in enumerate(runtime_graph.node_order)}
    assert order[retrieval.id] < order[judge_node.node_id]
    assert order[judge_node.node_id] < order[combine_node.node_id]
    assert order[combine_node.node_id] < order[llm_node.node_id]


def test_api_op_reads_list_lambda_at_value_items_output() -> None:
    """An API-backed rowwise LLMChatOp reading a list-mode Lambda must bind the
    column to the python stage at ``value.items.output``."""
    stock = input_placeholder("Stock")
    explode = LambdaOp(
        [stock],
        _explode_fn,
        spec=LambdaSpec(
            fn_name=_explode_fn.__name__,
            code=_serialize_fn(_explode_fn),
            mode=PythonMode.LIST,
        ),
    )
    llm = LLMChatOp(
        [OpMessage(role="user", content="Summarize the rows.")],
        config=GenerationConfig(
            model="meta-llama/Llama-3.1-8B-Instruct",
            api=ApiConfig(),
        ),
        rowwise_template="Summarize {value}.",
        rowwise_columns=build_column_table(
            [{"label": "value", "node": explode.id, "path": "items.output.value"}],
            "rowwise_columns",
        ),
    )
    llm.inputs.append(explode)
    output = as_output("result", llm)
    compiled = Graph.from_ops([output]).compile(Stock=["NVDA", "AAPL"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)

    (explode_node,) = [
        n for n in runtime_graph.nodes.values() if n.task_type == "python"
    ]
    assert explode_node.data_spec.model_dump(exclude_none=True)["mode"] == "list"
    (llm_node,) = runtime_graph.dsl_to_runtime[llm.id]
    node = runtime_graph.nodes[llm_node]
    assert node.data_spec.model_dump(exclude_none=True)["columns"][0] == {
        "label": "value",
        "node": explode_node.node_id,
        "path": "value.items.output.value",
    }


@pytest.mark.parametrize("mode", ["nope", "flatten"])
def test_an_unknown_lambda_mode_lists_only_the_lambda_modes(mode: str) -> None:
    """A python step's own modes are not Lambda modes, so the error must not
    offer them."""
    yaml_text = textwrap.dedent(f"""
        name: bad_mode
        inputs: {{Stock: [NVDA]}}
        ops:
        - {{id: Pick, op: LambdaOp, inputs: [Stock], fn_name: pick, mode: {mode},
           code: "def pick(c):\\n    return c[0][0]\\n"}}
        outputs:
        - {{name: out, ref: Pick}}
    """)
    with pytest.raises(ValueError) as exc_info:
        parse_yaml_payload(yaml_text)
    message = str(exc_info.value)
    assert "must be one of ['aligned', 'expand', 'list', 'reduce', 'row']" in message
    assert "flatten_step" not in message
