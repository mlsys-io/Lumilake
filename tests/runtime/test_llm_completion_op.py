"""Focused tests for raw string-prompt LLM generation."""

import textwrap

import pytest
from support.retrieval import retrieval_op

from lumilake import envs
from lumilake_server.common import ApiConfig, GenerationConfig, OutputEnforcement
from lumilake_server.graphs import Graph
from lumilake_server.ops import (
    PythonMode,
    as_output,
    input_placeholder,
    lambda_op,
    llm_completion,
)
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder


def test_completion_op_compiles_to_string_prompt_list_without_chat_template() -> None:
    op = llm_completion(
        prompt=["first raw prompt", "second raw prompt"],
        config=GenerationConfig(
            model="Qwen/Qwen3-8B",
            temperature=0.7,
            max_tokens=3000,
            extra_sampling_params={"stop_token_ids": [151645]},
        ),
    )
    compiled = Graph.from_ops([as_output("answer", op)]).compile()
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    node = runtime_graph.nodes[op.id]

    assert node.data_spec.model_dump(exclude_none=True) == {
        "type": "list",
        "items": ["first raw prompt", "second raw prompt"],
    }
    assert node.inference_spec["apply_chat_template"] is False
    assert node.inference_spec["temperature"] == 0.7
    assert node.inference_spec["max_tokens"] == 3000
    assert node.inference_spec["stop_token_ids"] == [151645]
    assert node.skip_when_all_inputs_empty is False


def test_completion_yaml_uses_string_prompt_and_no_chat_template() -> None:
    yaml_text = textwrap.dedent("""
        name: raw_prompts
        inputs:
          Prompt: ["first raw prompt", "second raw prompt"]
        ops:
          - id: Generate
            op: LLMCompletionOp
            inputs: [Prompt]
            prompt: Prompt
            config:
              model: Qwen/Qwen3-8B
              temperature: 0.7
              max_tokens: 3000
              extra_sampling_params:
                stop_token_ids: [151645]
        outputs:
          - name: answer
            ref: Generate
        """)
    spec = parse_yaml_payload(yaml_text)["raw_prompts"]
    compiled = Graph.from_json(spec["graph"]).compile(**spec["inputs"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    [node] = [
        node for node in runtime_graph.nodes.values() if node.task_type == "inference"
    ]

    assert node.data_spec.model_dump(exclude_none=True) == {
        "type": "list",
        "items": ["first raw prompt", "second raw prompt"],
    }
    assert node.inference_spec["apply_chat_template"] is False
    assert node.inference_spec["stop_token_ids"] == [151645]


def test_completion_prompt_from_upstream_lambda_binds_exact_runtime_path() -> None:
    prompt = input_placeholder("Prompt")
    render = lambda_op([prompt], lambda inputs: str(inputs[0]).upper())
    completion = llm_completion(
        prompt=render,
        config=GenerationConfig(model="Qwen/Qwen3-8B"),
    )
    compiled = Graph.from_ops([as_output("answer", completion)]).compile(
        Prompt=["first", "second"]
    )
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    node = runtime_graph.nodes[completion.id]

    assert node.data_spec.model_dump(exclude_none=True) == {
        "type": "list",
        "node": render.id,
        "path": "value.items.output",
    }
    assert render.id in node.dependencies
    assert node.inference_spec["apply_chat_template"] is False
    assert node.skip_when_all_inputs_empty is True


def test_completion_prompt_from_list_mode_lambda_skips_message_inference() -> None:
    prompt = input_placeholder("Prompt")
    render = lambda_op(
        [prompt],
        lambda inputs: [f"{value}?" for value in inputs[0]],
        mode=PythonMode.LIST,
    )
    completion = llm_completion(
        prompt=render,
        config=GenerationConfig(model="Qwen/Qwen3-8B"),
    )
    compiled = Graph.from_ops([as_output("answer", completion)]).compile(
        Prompt=["first", "second"]
    )
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    node = runtime_graph.nodes[completion.id]

    assert node.data_spec.model_dump(exclude_none=True) == {
        "type": "list",
        "node": render.id,
        "path": "value.items.output",
    }
    assert node.inference_spec["apply_chat_template"] is False


def test_completion_prompt_from_data_retrieval_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "LUMID_DATA_URL", "http://lumid-data")
    monkeypatch.setattr(envs, "LUMID_DATA_TOKEN", "test-token")
    stock = input_placeholder("Stock")
    retrieval = retrieval_op(
        data_spec={
            "type": "lumid",
            "mode": "sql",
            "template": "SELECT * FROM t WHERE symbol = :symbol",
            "params": [{"name": "symbol", "node": stock.id}],
        },
        inputs=[stock],
    )
    completion = llm_completion(
        prompt=retrieval,
        config=GenerationConfig(model="Qwen/Qwen3-8B"),
    )
    compiled = Graph.from_ops([as_output("answer", completion)]).compile(Stock=["NVDA"])

    with pytest.raises(ValueError, match="one prompt string per row"):
        RuntimeGraphBuilder().build(compiled)


def test_completion_op_rejects_api_mode() -> None:
    with pytest.raises(ValueError, match="API mode"):
        llm_completion(
            prompt=["raw"],
            config=GenerationConfig(
                model="org/model",
                api=ApiConfig(url="https://example.invalid/v1"),
            ),
        )


def test_completion_op_rejects_chat_template_kwargs() -> None:
    with pytest.raises(ValueError, match="chat_template_kwargs"):
        llm_completion(
            prompt=["raw"],
            config=GenerationConfig(
                model="Qwen/Qwen3-8B",
                chat_template_kwargs={"enable_thinking": False},
            ),
        )


def test_completion_refuses_output_enforcement_naming_the_op() -> None:
    """The refusal names the op and the setting."""
    with pytest.raises(
        ValueError,
        match=(
            "LLMCompletionOp does not support config.output_enforcement; use it only on"
            " LLMChatOp."
        ),
    ):
        llm_completion(
            prompt=["raw"],
            config=GenerationConfig(
                model="Qwen/Qwen3-8B",
                output_enforcement=OutputEnforcement(text_regex="^ok$"),
            ),
        )
