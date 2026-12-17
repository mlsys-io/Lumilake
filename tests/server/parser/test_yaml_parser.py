import textwrap
from pathlib import Path
from typing import Any

import pytest

from lumilake_server.common import ApiConfig
from lumilake_server.data_specs import GpuRequest, PythonMode, ReduceOnFail
from lumilake_server.graphs import Graph
from lumilake_server.ops import (
    InputOp,
    LambdaOp,
    LLMChatOp,
    MessageOp,
    OutputOp,
)
from lumilake_server.ops.entries import (
    ChatOpEntry,
    ClassificationOpEntry,
    DataOpEntry,
    FormatOpEntry,
    LambdaOpEntry,
    MessageOpEntry,
    RetrievalOpEntry,
)
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder


def _ensure_envs() -> None:
    pass


def test_single_data_op_compiles() -> None:
    yaml_text = textwrap.dedent("""
        name: single_data
        ops:
          - id: constant
            op: DataOp
            data: ["hello", "world"]
        outputs:
          - name: out
            ref: constant
        """)
    specs = parse_yaml_payload(yaml_text)
    assert set(specs) == {"single_data"}
    spec = specs["single_data"]
    graph = Graph.from_entries(spec)
    assert any(isinstance(op, OutputOp) for op in graph.iter_ops(OutputOp))


def test_inputs_and_outputs_wiring() -> None:
    yaml_text = textwrap.dedent("""
        name: echo
        inputs:
          query: ["NVDA"]
        ops:
          - id: formatted
            op: FormatOp
            inputs: [query]
            template: "Q: {q}"
            format_kwargs:
              q: query
        outputs:
          - name: result
            ref: formatted
        """)
    specs = parse_yaml_payload(yaml_text)
    spec = specs["echo"]
    graph = Graph.from_entries(spec)

    input_ops = list(graph.iter_ops(InputOp))
    output_ops = list(graph.iter_ops(OutputOp))
    assert len(input_ops) == 1
    assert input_ops[0].spec.name == "query"
    assert len(output_ops) == 1
    assert output_ops[0].spec.name == "result"

    compiled = graph.compile(**spec.inputs)
    assert compiled is not None


def test_multi_op_topology_inputs() -> None:
    yaml_text = textwrap.dedent("""
        name: multi
        inputs:
          q: ["x"]
        ops:
          - id: fmt
            op: FormatOp
            inputs: [q]
            template: "{v}"
            format_kwargs:
              v: q
          - id: summarize
            op: LLMChatOp
            inputs: [fmt]
            messages:
              - role: user
                content: fmt
            config:
              model: dummy-model
              temperature: 0.1
        outputs:
          - name: answer
            ref: summarize
        """)
    specs = parse_yaml_payload(yaml_text)
    spec = specs["multi"]

    # Find the LLM op dict (there should be exactly one). Each LLMChatOp has an
    # implicit MessageOp input.
    graph_dict = spec.ops
    llm_ops = [op for op in graph_dict.values() if op.op == "LLMChatOp"]
    msg_ops = [op for op in graph_dict.values() if op.op == "MessageOp"]
    fmt_ops = [op for op in graph_dict.values() if op.op == "FormatOp"]
    assert len(llm_ops) == 1
    assert len(msg_ops) == 1
    assert len(fmt_ops) == 1

    llm_op = llm_ops[0]
    msg_op = msg_ops[0]
    fmt_op = fmt_ops[0]

    # LLM -> Message -> Format -> Input.
    assert llm_op.inputs == [msg_op.id]
    assert fmt_op.id in msg_op.inputs
    input_op_ids = [op.id for op in graph_dict.values() if op.op == "InputOp"]
    assert len(input_op_ids) == 1
    assert input_op_ids[0] in fmt_op.inputs

    graph = Graph.from_entries(spec)
    assert list(graph.iter_ops(LLMChatOp))
    assert list(graph.iter_ops(MessageOp))


def test_data_retrieval_op_resolves_node_refs() -> None:
    _ensure_envs()
    yaml_text = textwrap.dedent("""
        name: retrieve
        inputs:
          entity: ["NVDA"]
        ops:
          - id: retrieval
            op: DataRetrievalOp
            inputs: [entity]
            data_spec:
              type: lumid
              mode: s3
              template: "docs/{name}.json"
              params:
                - label: name
                  node: entity
                  path: data
              encoding: utf-8
        outputs:
          - name: docs
            ref: retrieval
        """)
    specs = parse_yaml_payload(yaml_text)
    spec = specs["retrieve"]
    graph_dict = spec.ops

    retrieval_ops = [op for op in graph_dict.values() if op.op == "DataRetrievalOp"]
    assert len(retrieval_ops) == 1
    retrieval_op = retrieval_ops[0]
    assert isinstance(retrieval_op, RetrievalOpEntry)
    # node ref rewritten from 'entity' to the internal input op id.
    internal_node = retrieval_op.data_spec.params[0].node
    input_ops = [op for op in graph_dict.values() if op.op == "InputOp"]
    assert internal_node == input_ops[0].id

    graph = Graph.from_entries(spec)
    compiled = graph.compile(**spec.inputs)
    assert compiled is not None


def test_unknown_op_type_raises() -> None:
    yaml_text = textwrap.dedent("""
        name: bad
        ops:
          - id: wat
            op: NoSuchOp
        """)
    with pytest.raises(ValueError, match="unsupported op type"):
        parse_yaml_payload(yaml_text)


def test_dangling_reference_raises() -> None:
    yaml_text = textwrap.dedent("""
        name: dangling
        ops:
          - id: fmt
            op: FormatOp
            inputs: [missing]
            template: "{v}"
            format_kwargs:
              v: missing
        """)
    with pytest.raises(ValueError, match="unknown id"):
        parse_yaml_payload(yaml_text)


def test_duplicate_id_raises() -> None:
    yaml_text = textwrap.dedent("""
        name: dup
        ops:
          - id: same
            op: DataOp
            data: ["a"]
          - id: same
            op: DataOp
            data: ["b"]
        """)
    with pytest.raises(ValueError, match="duplicate id"):
        parse_yaml_payload(yaml_text)


def test_duplicate_id_across_input_and_op_raises() -> None:
    yaml_text = textwrap.dedent("""
        name: collision
        inputs:
          shared: ["a"]
        ops:
          - id: shared
            op: DataOp
            data: ["b"]
        """)
    with pytest.raises(ValueError, match="duplicate id"):
        parse_yaml_payload(yaml_text)


def test_accepts_dict_payload() -> None:
    payload = {
        "name": "from_dict",
        "ops": [
            {"id": "d", "op": "DataOp", "data": ["x"]},
        ],
        "outputs": [{"name": "out", "ref": "d"}],
    }
    specs = parse_yaml_payload(payload)
    assert set(specs) == {"from_dict"}


def test_output_refers_unknown_id_raises() -> None:
    yaml_text = textwrap.dedent("""
        name: out_bad
        ops:
          - id: d
            op: DataOp
            data: ["x"]
        outputs:
          - name: out
            ref: nope
        """)
    with pytest.raises(ValueError, match="output .* unknown id"):
        parse_yaml_payload(yaml_text)


def test_data_spec_param_node_must_reference_known_id() -> None:
    """A dangling ``data_spec.params[*].node`` ref raises loudly, not silently."""
    _ensure_envs()
    yaml_text = textwrap.dedent("""
        name: bad_param
        inputs:
          query: ["x"]
        ops:
          - id: retrieve
            op: DataRetrievalOp
            inputs: [query]
            data_spec:
              type: lumid
              mode: s3
              template: docs/{entity}.json
              params:
                - { label: entity, node: does_not_exist, path: data }
        """)
    with pytest.raises(ValueError, match="references unknown input/op id"):
        parse_yaml_payload(yaml_text)


def test_messages_ref_must_point_at_message_op() -> None:
    """``messages_ref`` pointing at a non-MessageOp must raise."""
    _ensure_envs()
    yaml_text = textwrap.dedent("""
        name: wrong_ref_type
        inputs:
          q: ["hi"]
        ops:
          - id: not_a_message
            op: DataOp
            data: ["x"]
          - id: answer
            op: LLMChatOp
            inputs: [q]
            messages_ref: not_a_message
            config:
              model: meta-llama/Llama-3.1-8B-Instruct
        """)
    with pytest.raises(ValueError, match="must reference a MessageOp"):
        parse_yaml_payload(yaml_text)


def test_llm_chat_bare_user_id_content_wraps_in_implicit_format_op() -> None:
    """A user-role message with content = bare upstream id auto-wraps into a FormatOp.

    Pins the behaviour the module docstring promises: ``content: retrieve``
    does NOT pass the literal string "retrieve" through — it detects that
    "retrieve" is a user-facing op id and synthesizes an implicit FormatOp
    whose ``_inputs`` point at that op. The MessageOp's content then points
    at the FormatOp, not the original op or the literal string.
    """
    _ensure_envs()
    yaml_text = textwrap.dedent("""
        name: ex
        inputs:
          query: ["NVDA"]
        ops:
          - id: retrieve
            op: DataRetrievalOp
            inputs: [query]
            data_spec:
              type: lumid
              mode: s3
              template: docs/{entity}.json
              params:
                - { label: entity, node: query, path: data }
          - id: summarize
            op: LLMChatOp
            inputs: [retrieve]
            messages:
              - { role: system, content: "You summarize documents." }
              - { role: user, content: retrieve }
            config: { model: meta-llama/Llama-3.1-8B-Instruct }
        outputs:
          - { name: out, ref: summarize }
        """)
    specs = parse_yaml_payload(yaml_text)
    graph = specs["ex"].ops
    op_types = {op.op for op in graph.values()}
    # An implicit FormatOp must have been synthesized for the bare ref.
    assert "FormatOp" in op_types
    format_ops = [op for op in graph.values() if op.op == "FormatOp"]
    assert len(format_ops) == 1
    fmt = format_ops[0]
    assert isinstance(fmt, FormatOpEntry)
    retrieve_id = next(op.id for op in graph.values() if op.op == "DataRetrievalOp")
    assert fmt.inputs == [retrieve_id]
    assert fmt.template == "{ref0}"
    assert fmt.format_kwargs == {"ref0": retrieve_id}

    # MessageOp's user message now points at the FormatOp (not the literal
    # "retrieve" string, and not the DataRetrievalOp directly).
    msg_op = next(op for op in graph.values() if op.op == "MessageOp")
    assert isinstance(msg_op, MessageOpEntry)
    user_msg = next(m for m in msg_op.messages if m.role == "user")
    assert user_msg.content == fmt.id
    # The literal system-message stays as-is, no wrapping.
    sys_msg = next(m for m in msg_op.messages if m.role == "system")
    assert sys_msg.content == "You summarize documents."


def test_llm_config_accepts_extended_sampler_fields() -> None:
    """Every typed GenerationConfig field is accepted by the YAML parser and
    persisted on the op spec; the allowlist is derived from the dataclass."""
    yaml_text = textwrap.dedent("""
        name: extended_sampler
        ops:
          - id: ask
            op: LLMChatOp
            messages:
              - role: user
                content: "hello"
            config:
              model: dummy-model
              temperature: 0.7
              top_p: 0.8
              top_k: 20
              min_p: 0.0
              presence_penalty: 1.5
              repetition_penalty: 1.0
              min_tokens: 4
              num_beams: 3
              output_enforcement: {text_regex: "^ok$"}
              chat_template_kwargs:
                enable_thinking: false
              extra_sampling_params:
                length_penalty: 1.1
        outputs:
          - name: out
            ref: ask
        """)
    specs = parse_yaml_payload(yaml_text)
    graph_dict = specs["extended_sampler"].ops
    llm_op = next(op for op in graph_dict.values() if op.op == "LLMChatOp")
    assert isinstance(llm_op, ChatOpEntry)
    cfg = llm_op.config
    assert cfg.top_k == 20
    assert cfg.min_p == 0.0
    assert cfg.repetition_penalty == 1.0
    assert cfg.min_tokens == 4
    assert cfg.chat_template_kwargs == {"enable_thinking": False}
    assert cfg.extra_sampling_params == {"length_penalty": 1.1}
    parsed = specs["extended_sampler"]
    (llm,) = list(Graph.from_entries(parsed).iter_ops(LLMChatOp))
    built = RuntimeGraphBuilder().build(Graph.from_entries(parsed).compile())
    assert built.nodes[llm.id].inference_spec["num_beams"] == 3
    assert (built.nodes[llm.id].output_enforcement or {})["text_regex"] == "^ok$"


def test_llm_config_accepts_api_block() -> None:
    """An ``api`` block on the config is accepted and persisted on the op."""
    yaml_text = textwrap.dedent("""
        name: api_llm
        ops:
          - id: ask
            op: LLMChatOp
            messages:
              - role: user
                content: "hello"
            config:
              model: dummy-model
              api:
                url: https://api.example.com/v1/chat/completions
                model: gpt-4o
        outputs:
          - name: out
            ref: ask
        """)
    specs = parse_yaml_payload(yaml_text)
    graph_dict = specs["api_llm"].ops
    llm_op = next(op for op in graph_dict.values() if op.op == "LLMChatOp")
    assert isinstance(llm_op, ChatOpEntry)
    assert llm_op.config.api is not None
    assert llm_op.config.api.model_dump(exclude_none=True) == {
        "url": "https://api.example.com/v1/chat/completions",
        "model": "gpt-4o",
    }


def test_llm_chat_config_requires_model_even_with_api_set() -> None:
    """API-mode LLMChatOp still requires a top-level ``config.model`` -
    ``config.api`` is a backend switch and must not relax the model
    requirement, so the workflow spec reads the same either way."""
    yaml_text = textwrap.dedent("""
        name: api_llm_no_model
        ops:
          - id: ask
            op: LLMChatOp
            messages:
              - role: user
                content: "hello"
            config:
              api: {}
        outputs:
          - name: out
            ref: ask
        """)
    with pytest.raises(ValueError, match="requires 'config' with a 'model' field"):
        parse_yaml_payload(yaml_text)


def test_llm_vision_config_still_requires_model_even_with_api_set() -> None:
    """LLMVisionOp requires ``config.model`` even when ``config.api`` is set,
    matching the parity contract that applies to every LLM op."""
    yaml_text = textwrap.dedent("""
        name: vision_no_model
        ops:
          - id: img
            op: DataOp
            data: ["images/cat.png"]
          - id: describe
            op: LLMVisionOp
            image_source: img
            messages:
              - role: user
                content: "describe this image"
            config:
              api: {}
        outputs:
          - name: out
            ref: describe
        """)
    with pytest.raises(ValueError, match="requires 'config' with a 'model' field"):
        parse_yaml_payload(yaml_text)


def test_a_non_model_config_error_keeps_its_own_message() -> None:
    # A missing model reads the op's wording; other config refusals do not.
    yaml_text = textwrap.dedent("""
        name: bad_beams
        ops:
          - id: c
            op: LLMChatOp
            messages:
              - role: user
                content: "hello"
            config:
              model: dummy-model
              num_beams: 0
        outputs:
          - name: out
            ref: c
        """)
    with pytest.raises(
        ValueError,
        match=r"'c': config.num_beams: Input should be greater than or equal to 1",
    ):
        parse_yaml_payload(yaml_text)


def test_a_classification_config_refuses_an_unknown_key() -> None:
    yaml_text = textwrap.dedent("""
        name: bad_classifier
        ops:
          - id: c
            op: ClassificationOp
            query: q
            candidates: q
            config:
              model: cross-encoder/mmarco
              foo: 1
          - id: q
            op: DataOp
            data: ["text"]
        outputs:
          - name: out
            ref: c
        """)
    with pytest.raises(
        ValueError, match=r"ClassificationOp 'c' config has unknown fields: \['foo'\]"
    ):
        parse_yaml_payload(yaml_text)


def test_a_static_classification_takes_a_literal_candidates_list() -> None:
    yaml_text = textwrap.dedent("""
        name: literal_candidates
        ops:
          - id: q
            op: DataOp
            data: ["text"]
          - id: c
            op: ClassificationOp
            query: q
            candidates: ["one", "two"]
            config:
              model: cross-encoder/mmarco
        outputs:
          - name: out
            ref: c
        """)
    graph = parse_yaml_payload(yaml_text)["literal_candidates"].ops
    classify = next(
        op for op in graph.values() if isinstance(op, ClassificationOpEntry)
    )
    literal = graph[classify.candidates]
    assert isinstance(literal, DataOpEntry)
    assert literal.data == ["one", "two"]


def test_a_nested_config_key_names_its_own_path() -> None:
    yaml_text = textwrap.dedent("""
        name: nested_config
        ops:
          - id: c
            op: LLMChatOp
            messages:
              - role: user
                content: "hello"
            config:
              model: dummy-model
              api:
                base_url: http://x
                foo: 1
        outputs:
          - name: out
            ref: c
        """)
    with pytest.raises(
        ValueError,
        match=r"LLMChatOp 'c': config\.api\.base_url: Extra inputs are not permitted;"
        r" LLMChatOp 'c': config\.api\.foo: Extra inputs are not permitted",
    ):
        parse_yaml_payload(yaml_text)


def test_a_repeat_body_config_groups_under_its_own_op() -> None:
    yaml_text = textwrap.dedent("""
        name: repeat_config
        ops:
          - id: s
            op: DataOp
            data: ["x"]
          - id: r
            op: RepeatOp
            times: 2
            input: s
            output: c
            body:
              - id: c
                op: LLMChatOp
                inputs: [s]
                messages:
                  - role: user
                    content: "hello"
                config:
                  model: dummy-model
                  foo: 1
        outputs:
          - name: out
            ref: r
        """)
    with pytest.raises(
        ValueError,
        match=r"LLMChatOp 'c' config has unknown fields: \['foo'\]\. Use"
        " 'extra_sampling_params'",
    ):
        parse_yaml_payload(yaml_text)


def test_a_repeat_body_nested_config_key_names_the_inner_op() -> None:
    yaml_text = textwrap.dedent("""
        name: repeat_nested
        ops:
          - id: s
            op: DataOp
            data: ["x"]
          - id: r
            op: RepeatOp
            times: 2
            input: s
            output: c
            body:
              - id: c
                op: LLMChatOp
                inputs: [s]
                messages:
                  - role: user
                    content: "hello"
                config:
                  model: dummy-model
                  api:
                    foo: 1
        outputs:
          - name: out
            ref: r
        """)
    with pytest.raises(
        ValueError, match=r"LLMChatOp 'c': config\.api\.foo: Extra inputs"
    ):
        parse_yaml_payload(yaml_text)


def test_a_repeat_body_config_value_error_names_the_inner_op() -> None:
    yaml_text = textwrap.dedent("""
        name: repeat_beams
        ops:
          - id: s
            op: DataOp
            data: ["x"]
          - id: r
            op: RepeatOp
            times: 2
            input: s
            output: c
            body:
              - id: c
                op: LLMChatOp
                inputs: [s]
                messages:
                  - role: user
                    content: "hello"
                config:
                  model: dummy-model
                  num_beams: 0
        outputs:
          - name: out
            ref: r
        """)
    with pytest.raises(
        ValueError,
        match=r"'c': config.num_beams: Input should be greater than or equal to 1",
    ):
        parse_yaml_payload(yaml_text)


def test_an_id_less_repeat_body_op_is_named_by_its_repeat() -> None:
    yaml_text = textwrap.dedent("""
        name: repeat_anon
        ops:
          - id: s
            op: DataOp
            data: ["x"]
          - id: r
            op: RepeatOp
            times: 2
            input: s
            output: c
            body:
              - op: LLMChatOp
                inputs: [s]
                messages:
                  - role: user
                    content: "hello"
                config:
                  model: dummy-model
                  foo: 1
        outputs:
          - name: out
            ref: r
        """)
    with pytest.raises(
        ValueError,
        match=r"RepeatOp 'r' body\[0\]: missing 'id'; RepeatOp 'r' body\[0\] config has"
        r" unknown fields: \['foo'\]",
    ):
        parse_yaml_payload(yaml_text)


def test_two_ops_with_one_id_keep_separate_config_parts() -> None:
    yaml_text = textwrap.dedent("""
        name: same_id
        ops:
          - id: c
            op: LLMChatOp
            messages:
              - role: user
                content: "a"
            config:
              model: dummy-model
              foo: 1
          - id: c
            op: LLMChatOp
            messages:
              - role: user
                content: "b"
            config:
              model: dummy-model
              bar: 1
        outputs:
          - name: out
            ref: c
        """)
    with pytest.raises(
        ValueError,
        match=r"LLMChatOp 'c' config has unknown fields: \['foo'\].*; LLMChatOp 'c'"
        r" config has unknown fields: \['bar'\]",
    ):
        parse_yaml_payload(yaml_text)


def test_llm_config_rejects_unknown_field() -> None:
    """Unknown top-level keys still fail — extra_sampling_params is the
    escape hatch for vendor-specific samplers."""
    yaml_text = textwrap.dedent("""
        name: bad_field
        ops:
          - id: ask
            op: LLMChatOp
            messages:
              - role: user
                content: "hello"
            config:
              model: dummy-model
              not_a_real_sampler: 0.5
        outputs:
          - name: out
            ref: ask
        """)
    with pytest.raises(
        ValueError,
        match=r"config has unknown fields: \['not_a_real_sampler'\]\. Use"
        " 'extra_sampling_params'",
    ):
        parse_yaml_payload(yaml_text)


def test_an_unknown_key_on_a_non_lambda_entry_is_refused() -> None:
    # Main ignored it; a key no op type names is refused, naming op and field.
    yaml_text = textwrap.dedent("""
        name: unknown_key
        ops:
          - id: d
            op: DataOp
            data: ["x"]
            bogus: 1
        outputs:
          - name: out
            ref: d
        """)
    with pytest.raises(ValueError, match=r"DataOp 'd': bogus: Extra inputs"):
        parse_yaml_payload(yaml_text)


def test_api_chat_api_template_names_a_model_on_every_llm_op() -> None:
    """The committed hybrid-api-chat-chain.yaml example must parse under the parity
    contract: every LLMChatOp - API-backed or local - names a ``config.model``,
    so the workflow spec reads the same regardless of ``config.api``."""
    yaml_text = Path("examples/templates/yaml/hybrid-api-chat-chain.yaml").read_text()
    specs = parse_yaml_payload(yaml_text)
    spec = specs["hybrid-api-chat-chain"]
    graph = Graph.from_entries(spec)
    llm_ops = list(graph.iter_ops(LLMChatOp))
    assert len(llm_ops) == 3
    for op in llm_ops:
        assert op.spec.config.model, f"{op.id} must name a config.model"
    api_ops = [op for op in llm_ops if op.spec.config.api is not None]
    assert len(api_ops) == 2
    for op in api_ops:
        api = op.spec.config.api
        assert api is not None
        assert api.timeout_sec == 300.0


def test_api_concurrency_yaml_round_trip() -> None:
    yaml_text = textwrap.dedent("""
        name: api_concurrency
        inputs:
          Query: ["hello"]
        ops:
          - id: Ask
            op: LLMChatOp
            inputs: [Query]
            messages:
              - role: user
                content: Query
            config:
              model: org/model
              api:
                url: https://api.example.com/v1/chat/completions
                authorization: Bearer caller-key
                concurrency: 8
        outputs:
          - name: answer
            ref: Ask
        """)
    spec = parse_yaml_payload(yaml_text)["api_concurrency"]
    graph = Graph.from_entries(spec)
    (llm,) = list(graph.iter_ops(LLMChatOp))
    assert llm.spec.config.api is not None
    assert llm.spec.config.api.concurrency == 8
    compiled = graph.compile(**spec.inputs)
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    node = runtime_graph.nodes[llm.id]
    assert node.to_flowmesh_node()["spec"]["api"]["concurrency"] == 8


@pytest.mark.parametrize("concurrency", [0, -1, 9, "16", 1.5])
def test_api_concurrency_rejects_invalid_values(concurrency: Any) -> None:
    with pytest.raises(ValueError):
        ApiConfig(concurrency=concurrency)


def test_api_concurrency_accepts_the_cap() -> None:
    assert ApiConfig(concurrency=8).concurrency == 8


def test_llm_config_rejects_a_negative_api_retries() -> None:
    """An op's ``config.api`` is held to ``ApiConfig``, and the refusal names the
    op and the field."""
    yaml_text = textwrap.dedent("""
        name: bad_api_retries
        ops:
          - id: ask
            op: LLMChatOp
            messages:
              - role: user
                content: "hello"
            config:
              model: dummy-model
              api:
                retries: -1
        outputs:
          - name: out
            ref: ask
        """)
    with pytest.raises(ValueError, match=r"LLMChatOp 'ask': config\.api\.retries:"):
        parse_yaml_payload(yaml_text)


def test_lambda_op_mode_round_trip() -> None:
    """``mode: list`` on a LambdaOp survives the YAML -> graph round trip, and
    an unknown mode is rejected."""
    yaml_text = textwrap.dedent("""
        name: lambda_mode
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
        outputs:
          - { name: out, ref: explode }
        """)
    specs = parse_yaml_payload(yaml_text)
    spec = specs["lambda_mode"]
    graph = Graph.from_entries(spec)
    lambda_ops = [op for op in graph.iter_ops() if isinstance(op, LambdaOp)]
    assert len(lambda_ops) == 1
    assert lambda_ops[0].spec.mode == "list"


def test_lambda_op_unknown_mode_rejected() -> None:
    yaml_text = textwrap.dedent("""
        name: lambda_bad_mode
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
            mode: bogus
        outputs:
          - { name: out, ref: explode }
        """)
    with pytest.raises(ValueError, match="mode"):
        parse_yaml_payload(yaml_text)


def _messages_payload(**column: Any) -> dict[str, Any]:
    return {
        "name": "messages_column",
        "inputs": {"rows": ["{}"]},
        "ops": [
            {
                "id": "prompts",
                "op": "LambdaOp",
                "inputs": ["rows"],
                "fn_name": "messages",
                "code": "def messages(items):\n    return items[0]\n",
                "mode": "list",
            },
            {
                "id": "turn",
                "op": "LLMChatOp",
                "inputs": ["prompts"],
                "config": {"model": "dummy-model"},
                **column,
            },
        ],
        "outputs": [{"name": "result", "ref": "turn"}],
    }


def test_messages_column_parses_into_a_list_fed_chat_op() -> None:
    """The column's producer becomes an input of the model, and the empty
    MessageOp stands in for the prompt the column replaces."""
    column = {"rowwise_messages": {"node": "prompts", "path": "items.output"}}
    graph = Graph.from_entries(
        parse_yaml_payload(_messages_payload(**column))["messages_column"]
    )
    (turn,) = graph.iter_ops(LLMChatOp)
    (prompts,) = graph.iter_ops(LambdaOp)
    assert turn.rowwise_messages_op is prompts
    assert turn.spec.rowwise_messages is not None
    assert turn.spec.rowwise_messages.path == "items.output"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"op": "LLMVisionOp", "image_source": "prompts"}, "does not support"),
        (
            {"messages": [{"role": "user", "content": "x"}]},
            "combines rowwise_messages with messages",
        ),
        ({"system_messages": ["s"]}, "system_messages"),
        ({"return_history": True}, "return_history"),
        ({"rowwise_template": "{q}"}, "rowwise_template"),
        ({"rowwise_columns": []}, "rowwise_columns"),
        ({"aggregate_table": []}, "aggregate_table"),
        ({"rowwise_messages": {"node": "missing"}}, "known node"),
        ({"inputs": ["rows"]}, "not listed in the op's inputs"),
    ],
)
def test_messages_column_is_refused_beside_prompt_fields_and_outside_chat(
    fields: dict[str, Any], message: str
) -> None:
    """A field the column would make moot, a node the workflow lacks, and a
    non-chat op are all refused."""
    payload = _messages_payload(
        rowwise_messages={"node": "prompts", "path": "items.output"}
    )
    payload["ops"][1] = {**payload["ops"][1], **fields}
    with pytest.raises(ValueError, match=message):
        graph = parse_yaml_payload(payload)["messages_column"]
        Graph.from_entries(graph)


def _gpu_lambda_yaml(gpu: str) -> str:
    return textwrap.dedent(f"""
        name: lambda_gpu
        inputs:
          stock: ["NVDA"]
        ops:
          - id: measure
            op: LambdaOp
            inputs: [stock]
            fn_name: measure
            code: |
              def measure(inputs):
                  return str(inputs[0])
            image: ghcr.io/me/bench:1
            gpu: {gpu}
        outputs:
          - {{ name: out, ref: measure }}
        """)


def test_lambda_op_gpu_request_round_trips_and_rejects_a_bad_count() -> None:
    specs = parse_yaml_payload(_gpu_lambda_yaml("{count: 1, memory: 24Gi}"))
    graph = Graph.from_entries(specs["lambda_gpu"])
    (op,) = [op for op in graph.iter_ops() if isinstance(op, LambdaOp)]
    assert op.spec.gpu == GpuRequest(count=1, memory="24Gi")
    with pytest.raises(ValueError, match="gpu.count: Input should be greater"):
        parse_yaml_payload(_gpu_lambda_yaml("{count: 0}"))
    with pytest.raises(ValueError, match="gpu.memory: String should match"):
        parse_yaml_payload(_gpu_lambda_yaml("{count: 1, memory: 24G}"))


def test_lambda_entry_refuses_a_key_it_does_not_name() -> None:
    """A LambdaOp entry is closed: a misspelt or parser-owned key is refused and
    the error names it, rather than the field being dropped."""
    payload = textwrap.dedent("""
        name: lambda_typo
        inputs:
          stock: ["NVDA"]
        ops:
          - id: l
            op: LambdaOp
            inputs: [stock]
            fn_name: f
            code: |
              def f(inputs):
                  return inputs[0]
            row: x
        outputs:
          - {name: out, ref: l}
        """)
    with pytest.raises(ValueError, match="row: Extra inputs are not permitted"):
        parse_yaml_payload(payload)


def test_a_lambda_entry_keeps_its_loop_cap() -> None:
    """A YAML Lambda's ``max_iter`` reaches the entry and the compiled op."""
    payload = textwrap.dedent("""
        name: lambda_loop
        inputs:
          stock: ["NVDA"]
        ops:
          - id: step
            op: LambdaOp
            inputs: [stock]
            fn_name: step
            code: |
              def step(items):
                  return items
            mode: expand
            max_iter: 3
        outputs:
          - { name: out, ref: step }
        """)
    spec = parse_yaml_payload(payload)["lambda_loop"]
    (entry,) = [op for op in spec.ops.values() if isinstance(op, LambdaOpEntry)]
    assert entry.max_iter == 3
    (op,) = Graph.from_entries(spec).iter_ops(LambdaOp)
    assert op.max_iter == 3


def test_a_lambda_entry_carries_every_document_field() -> None:
    """Each field a LambdaOp document sets reaches its entry unchanged."""
    payload = textwrap.dedent("""
        name: lambda_fields
        inputs:
          stock: ["NVDA"]
        ops:
          - id: step
            op: LambdaOp
            inputs: [stock]
            fn_name: step
            code: |
              def step(rows):
                  return rows
            mode: reduce
            by: unit
            timeout_s: 30
            memory_mb: 512
            expected_runtime_s: 10
            cache: true
            on_fail: drop_failed
            max_iter: 4
        outputs:
          - { name: out, ref: step }
        """)
    spec = parse_yaml_payload(payload)["lambda_fields"]
    (entry,) = [op for op in spec.ops.values() if isinstance(op, LambdaOpEntry)]
    assert entry.fn_name == "step"
    assert entry.mode is PythonMode.REDUCE
    assert entry.by == "unit"
    assert entry.timeout_s == 30
    assert entry.memory_mb == 512
    assert entry.expected_runtime_s == 10
    assert entry.cache is True
    assert entry.on_fail is ReduceOnFail.DROP_FAILED
    assert entry.max_iter == 4
    assert entry.clears_markers is False


def test_column_without_data_or_node_names_the_field() -> None:
    """A column with neither ``data`` nor ``node`` is refused, naming the field."""
    payload = _messages_payload(
        messages=[{"role": "user", "content": ""}],
        rowwise_columns=[{"label": "topic"}],
    )
    with pytest.raises(ValueError, match=r"rowwise_columns\[0\]\.node"):
        parse_yaml_payload(payload)


def test_a_yaml_job_seed_is_a_document_field() -> None:
    """The top-level ``seed`` is read once with the document, defaulting to 0."""
    payload = """\
name: seeded
seed: 7
inputs: {rows: ['a']}
ops:
  - {id: step, op: LambdaOp, inputs: [rows], fn_name: f, code: 'def f(x): return x'}
outputs: [{name: out, ref: step}]
"""
    assert parse_yaml_payload(payload)["seeded"].seed == 7
    assert parse_yaml_payload(payload.replace("seed: 7\n", ""))["seeded"].seed == 0
    with pytest.raises(ValueError, match="seed: Input should be a valid integer"):
        parse_yaml_payload(payload.replace("seed: 7", "seed: seven"))


def test_yaml_batch_python_steps_option_round_trips() -> None:
    text = textwrap.dedent("""
        name: batched
        fuse_python_steps: true
        batch_python_steps: true
        ops:
          - id: constant
            op: DataOp
            data: ["a"]
        """)
    spec = parse_yaml_payload(text)["batched"]
    assert (spec.fuse_python_steps, spec.batch_python_steps) == (True, True)
    default = parse_yaml_payload(
        "name: plain\nops:\n  - {id: c, op: DataOp, data: [a]}\n"
    )
    assert next(iter(default.values())).batch_python_steps is False
