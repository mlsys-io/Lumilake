import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from lumilake import envs
from lumilake_server.graphs import Graph
from lumilake_server.ops import LambdaOp, LLMChatOp, OutputOp
from lumilake_server.ops.entries import (
    ChatOpEntry,
    FormatOpEntry,
    MessageOpEntry,
    OpEntry,
    RetrievalOpEntry,
)
from lumilake_server.parser import parse_n8n_payload
from lumilake_server.parser.n8n import extract_chat_trigger_inputs
from lumilake_server.parser.n8n_models import (
    Connection,
    ModelConfig,
    ModelSpec,
    N8nExportWorkflow,
    N8nNode,
)
from lumilake_server.parser.n8n_nodes.constants import (
    N8N_AGENT_NODE,
    N8N_CHAT_TRIGGER,
    N8N_POSTGRES_NODE,
    N8N_S3_NODE,
)
from lumilake_server.parser.n8n_nodes.entries import OpContext
from lumilake_server.parser.n8n_nodes.llm import (
    _build_aggregate_prompt_content,
    _build_prompt_content,
    _build_rowwise_prompt_content,
    _extract_rowwise_columns,
)
from lumilake_server.parser.n8n_nodes.references import items_path
from lumilake_server.parser.n8n_nodes.tables import make_ops
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from tests.support.lumid_envs import set_lumid_env

TEMPLATE_DIR = Path(__file__).resolve().parents[3] / "examples" / "templates" / "n8n"

_NODE: TypeAdapter[N8nNode] = TypeAdapter(N8nNode)


def read_node(data: dict) -> N8nNode:
    """Validate one node through the union, as the export does."""
    return _NODE.validate_python(data)


def _load_template(path: Path) -> dict:
    return json.loads(path.read_text())


def _default_input_value(name: str) -> str:
    lowered = name.lower()
    if "question" in lowered or "query" in lowered:
        return "What is 2+2?"
    if "entity" in lowered or "stock" in lowered:
        return "NVDA"
    return "test"


def _build_inputs(workflow: dict) -> dict[str, list[str]]:
    """One placeholder value per chat trigger, in the shape the parser reads."""
    triggers = extract_chat_trigger_inputs(N8nExportWorkflow.model_validate(workflow))
    if not triggers:
        raise ValueError("workflow missing chat trigger inputs")
    return {name: [_default_input_value(name)] for name in triggers}


@pytest.mark.parametrize(
    "template_path",
    sorted(TEMPLATE_DIR.glob("*.json")),
    ids=lambda p: str(p.relative_to(TEMPLATE_DIR)),
)
def test_parse_n8n_templates(template_path: Path, monkeypatch: pytest.MonkeyPatch):
    set_lumid_env(monkeypatch)

    workflow = _load_template(template_path)
    inputs = _build_inputs(workflow)
    payload = {
        "graphs": [{"name": template_path.stem, "workflow": workflow, "inputs": inputs}]
    }

    graph_specs = parse_n8n_payload(payload)
    assert len(graph_specs) == 1

    spec = graph_specs[template_path.stem]
    graph = Graph.from_entries(spec)
    compiled = graph.compile(**spec.inputs)
    assert compiled is not None
    assert list(graph.iter_ops(OutputOp)), "expected at least one output op"

    # Verify every DataRetrievalOp carries the new lumid wire format
    from lumilake_server.ops import DataRetrievalOp as _DROp

    for op in graph.iter_ops(_DROp):
        retrieval = op.spec
        assert retrieval.type == "lumid", f"op {op.id} has type {retrieval.type!r}"
        assert retrieval.mode in {
            "sql",
            "s3",
            "agent",
        }, f"op {op.id} has unknown mode {retrieval.mode!r}"
        assert "connection_string" not in (op.spec.model_extra or {})


def test_rowwise_agent_reference_uses_table_path() -> None:
    node_map = {
        "Agent": read_node(
            {
                "name": "Agent",
                "type": N8N_AGENT_NODE,
                "parameters": {},
                "notes": {"schema-scope": "s.t"},
            }
        ),
    }
    op_ids = {"Agent": "op_agent"}
    columns = _extract_rowwise_columns(
        "Summarize {{ $('Agent') }}",
        node_map,
        op_ids,
        inputs={},
    )
    assert any(col.node == "op_agent" and col.path == "items.table" for col in columns)


def _rowwise_trigger_workflow() -> dict:
    return {
        "nodes": [
            {
                "parameters": {"options": {}},
                "type": N8N_CHAT_TRIGGER,
                "name": "Topic",
                "id": "t1",
                "typeVersion": 1.4,
            },
            {
                "parameters": {"model": "Qwen/Qwen3-8B", "options": {}},
                "type": "@n8n/n8n-nodes-langchain.lmOpenHuggingFaceInference",
                "name": "Model",
                "id": "m1",
                "typeVersion": 1,
            },
            {
                "parameters": {
                    "text": "=Explain {{ $('Topic') }}.",
                    "messages": {"messageValues": []},
                },
                "type": "@n8n/n8n-nodes-langchain.chainLlm",
                "name": "Ask",
                "id": "a1",
                "typeVersion": 1.9,
                "notes": json.dumps(
                    {"op-type": "text-generation", "mode": "rowwise", "is-output": True}
                ),
            },
        ],
        "connections": {
            "Topic": {"main": [[{"node": "Ask", "type": "main", "index": 0}]]},
            "Model": {
                "ai_languageModel": [
                    [{"node": "Ask", "type": "ai_languageModel", "index": 0}]
                ]
            },
        },
    }


def test_rowwise_trigger_column_keeps_its_input_ref_through_the_graph() -> None:
    """A rowwise column projected from the trigger keeps ``input_ref`` with no path."""
    payload = {
        "graphs": [
            {
                "name": "trigger_column",
                "workflow": _rowwise_trigger_workflow(),
                "inputs": {"Topic": ["a database index"]},
            }
        ]
    }
    spec = parse_n8n_payload(payload)["trigger_column"]
    graph = Graph.from_entries(spec)
    (llm_op,) = (op for op in graph.iter_ops(LLMChatOp) if op.spec.rowwise_columns)
    (column,) = llm_op.spec.rowwise_columns or []
    assert column.label == "Topic"
    assert column.input_ref == {"key": "Topic", "path": None}


def test_aggregate_upstream_sql_reference_uses_table_path() -> None:
    node_map = {
        "SQL": read_node({"name": "SQL", "type": N8N_POSTGRES_NODE, "parameters": {}}),
    }
    op_ids = {"Main": "op_main"}
    prompt = (
        "Build a digest.\n" "```table\n" "summary: {{ $('SQL').item.synopsis }}\n" "```"
    )
    _, table_spec = _build_aggregate_prompt_content(
        prompt, op_ids, upstream_main="Main", node_map=node_map
    )
    assert any(
        col.node == "op_main" and col.path == "items.table.synopsis"
        for col in table_spec
    )


def test_parse_n8n_templates_agent_missing_lumid_data_url_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runtime graph builder raises when LUMID_DATA_URL is missing."""
    monkeypatch.setattr(envs, "LUMID_DATA_URL", "")
    monkeypatch.setattr(envs, "LUMID_DATA_TOKEN", "tok")

    agent_template = TEMPLATE_DIR / "agent-retrieval.json"
    if not agent_template.exists():
        pytest.skip("agent-retrieval.json not found")
    workflow = _load_template(agent_template)
    inputs = _build_inputs(workflow)
    payload = {
        "graphs": [
            {"name": agent_template.stem, "workflow": workflow, "inputs": inputs}
        ]
    }
    graph_specs = parse_n8n_payload(payload)
    spec = graph_specs[agent_template.stem]
    compiled = Graph.from_entries(spec).compile(**spec.inputs)
    with pytest.raises(ValueError, match="LUMID_DATA_URL"):
        RuntimeGraphBuilder().build(compiled)


def test_image_generation_digest_uses_row_summary_aggregate_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_lumid_env(monkeypatch)

    template_path = TEMPLATE_DIR / "image-generation.json"
    workflow = _load_template(template_path)
    payload = {
        "graphs": [
            {
                "name": "image-generation",
                "workflow": workflow,
                "inputs": {"Stock": ["NVDA", "MSFT", "AAPL"]},
            }
        ]
    }
    graph_specs = parse_n8n_payload(payload)
    graph_json = graph_specs["image-generation"].ops
    llm_ops = [op for op in graph_json.values() if op.op == "LLMChatOp"]
    assert llm_ops

    row_summary = next(
        op
        for op in llm_ops
        if isinstance(op, ChatOpEntry)
        and isinstance(op.rowwise_template, str)
        and "Summarize one article" in op.rowwise_template
    )
    rowwise_columns = row_summary.rowwise_columns
    assert rowwise_columns
    assert any(
        col.label == "symbol" and col.path == "items.table.symbol"
        for col in rowwise_columns
    )

    digest_op = next(
        op
        for op in llm_ops
        if isinstance(op, ChatOpEntry)
        and op.aggregate_table
        and any(col.label == "summary" for col in op.aggregate_table)
    )
    aggregate_table = digest_op.aggregate_table
    assert aggregate_table is not None
    summary_col = next(col for col in aggregate_table if col.label == "summary")
    assert summary_col.path == "items.output"
    assert summary_col.node == row_summary.id
    assert row_summary.id in digest_op.inputs


@pytest.mark.parametrize(
    ("op_type", "notes_extra", "op"),
    [
        ("image-generation", {}, "ImageGenerationOp"),
        ("image-understanding", {"image-input": "{{ $('Input') }}"}, "LLMVisionOp"),
    ],
    ids=["image-generation", "image-understanding"],
)
@pytest.mark.parametrize("mode", ["rowwise", "aggregate"])
def test_an_image_chain_with_a_mode_keeps_its_op_type(
    op_type: str, notes_extra: dict, op: str, mode: str
) -> None:
    """A `mode` an image op type has no builder for still builds that op type,
    as on main: the lookup falls back to the op type's own builder."""
    workflow = {
        "nodes": [
            {
                "parameters": {"options": {}},
                "type": N8N_CHAT_TRIGGER,
                "name": "Input",
            },
            {
                "parameters": {"model": "m1", "options": {}},
                "type": "@n8n/n8n-nodes-langchain.lmOpenHuggingFaceInference",
                "name": "Model",
            },
            {
                "parameters": {
                    "text": "Do {{ $('Input') }}.",
                    "messages": {"messageValues": []},
                },
                "type": "@n8n/n8n-nodes-langchain.chainLlm",
                "name": "Chain",
                "notes": json.dumps({"op-type": op_type, "mode": mode, **notes_extra}),
            },
        ],
        "connections": {
            "Input": {"main": [[{"node": "Chain", "type": "main", "index": 0}]]},
            "Model": {
                "ai_languageModel": [
                    [{"node": "Chain", "type": "ai_languageModel", "index": 0}]
                ]
            },
        },
    }
    payload = {
        "graphs": [{"name": "g", "workflow": workflow, "inputs": {"Input": ["x"]}}]
    }
    parsed = parse_n8n_payload(payload)["g"]
    assert op in {entry.op for entry in parsed.ops.values()}
    assert "LLMChatOp" not in {entry.op for entry in parsed.ops.values()}


def test_referenced_op_path_agent_uses_table() -> None:
    agent = read_node(
        {
            "name": "A",
            "type": N8N_AGENT_NODE,
            "parameters": {"text": "f"},
            "notes": '{"schema-scope": "s"}',
        }
    )
    sql = read_node({"name": "SQL", "type": N8N_POSTGRES_NODE, "parameters": {}})
    s3 = read_node({"name": "S3", "type": N8N_S3_NODE, "parameters": {}})
    assert items_path(agent, None) == "items.table"
    assert items_path(sql, "symbol") == "items.table.symbol"
    assert items_path(s3, None) == "items.content"
    assert items_path(None, None) == "items.output"


def _code_node_workflow(notes: str) -> dict:
    return {
        "nodes": [
            {
                "parameters": {},
                "type": N8N_CHAT_TRIGGER,
                "name": "Input",
                "id": "input-node",
                "typeVersion": 1,
            },
            {
                "parameters": {"pythonCode": "return 'hi'"},
                "type": "n8n-nodes-base.code",
                "name": "Code",
                "id": "code-node",
                "typeVersion": 1,
                "notes": notes,
            },
        ],
        "connections": {
            "Input": {"main": [[{"node": "Code", "type": "main", "index": 0}]]}
        },
    }


_SQL_UPSTREAM = {
    "parameters": {"operation": "executeQuery", "query": "SELECT 1 ORDER BY 1"},
    "type": N8N_POSTGRES_NODE,
    "name": "SQL",
    "id": "sql-node",
    "typeVersion": 1,
}
_AGENT_UPSTREAM = {
    "parameters": {"text": "Find the profile for {{ $('Input') }}."},
    "type": N8N_AGENT_NODE,
    "name": "Agent",
    "id": "agent-node",
    "typeVersion": 1,
    "notes": json.dumps({"schema-scope": "s.t"}),
}


@pytest.mark.parametrize(
    ("upstream", "kept"),
    [(_SQL_UPSTREAM, False), (_AGENT_UPSTREAM, True)],
    ids=["postgres-fed-code-node", "agent-fed-code-node"],
)
def test_n8n_code_node_inputs_follow_the_upstream_type(
    upstream: dict, kept: bool
) -> None:
    """A code node takes an ordinary upstream as its input and dependency, and
    skips a data source, which answers references with its own rows."""
    workflow = {
        "nodes": [
            {
                "parameters": {},
                "type": N8N_CHAT_TRIGGER,
                "name": "Input",
                "id": "input-node",
                "typeVersion": 1,
            },
            upstream,
            {
                "parameters": {"pythonCode": "return 'hi'"},
                "type": "n8n-nodes-base.code",
                "name": "Code",
                "id": "code-node",
                "typeVersion": 1,
                "notes": json.dumps({"is-output": True}),
            },
        ],
        "connections": {
            "Input": {
                "main": [[{"node": upstream["name"], "type": "main", "index": 0}]]
            },
            upstream["name"]: {
                "main": [[{"node": "Code", "type": "main", "index": 0}]]
            },
        },
    }
    payload = {
        "graphs": [{"name": "g0", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}]
    }
    if not kept:
        # A data source is no input at all, so a code node that has only one
        # fails the way it does when it has none.
        with pytest.raises(ValueError, match="Code node 'Code' missing inputs"):
            parse_n8n_payload(payload)
        return

    parsed = parse_n8n_payload(payload)["g0"].ops
    code_id = next(op_id for op_id, op in parsed.items() if op.op == "LambdaOp")
    upstream_id = next(
        op_id
        for op_id, op in parsed.items()
        if isinstance(op, RetrievalOpEntry) and op.data_spec.mode != "sql"
    )
    assert upstream_id in parsed[code_id].inputs

    graph = Graph.from_entries(parse_n8n_payload(payload)["g0"])
    lambdas = list(graph.iter_ops(LambdaOp))
    assert len(lambdas) == 1
    assert upstream_id in {op.id for op in lambdas[0].inputs}


def test_n8n_code_node_image_reaches_the_op() -> None:
    workflow = _code_node_workflow('{"image":"my/lambda:1"}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    spec = parse_n8n_payload(payload)["graph"]
    graph = Graph.from_entries(spec)
    from lumilake_server.ops import LambdaOp as _LambdaOp

    (op,) = [o for o in graph.iter_ops() if isinstance(o, _LambdaOp)]
    assert op.spec.image == "my/lambda:1"


def test_n8n_code_node_expected_runtime_reaches_the_op() -> None:
    workflow = _code_node_workflow('{"expected-runtime-s": 5}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    spec = parse_n8n_payload(payload)["graph"]
    graph = Graph.from_entries(spec)
    from lumilake_server.ops import LambdaOp as _LambdaOp

    (op,) = [o for o in graph.iter_ops() if isinstance(o, _LambdaOp)]
    assert op.spec.expected_runtime_s == 5


def test_n8n_code_node_mode_reaches_the_op() -> None:
    workflow = _code_node_workflow('{"mode":"reduce","by":"id"}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    spec = parse_n8n_payload(payload)["graph"]
    graph = Graph.from_entries(spec)
    from lumilake_server.ops import LambdaOp as _LambdaOp

    (op,) = [o for o in graph.iter_ops() if isinstance(o, _LambdaOp)]
    assert op.spec.mode == "reduce"
    assert op.spec.by == "id"


def test_n8n_code_node_rejects_an_unknown_mode() -> None:
    workflow = _code_node_workflow('{"mode":"rowwise"}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="n8n node 'Code': notes[.]mode:"):
        parse_n8n_payload(payload)


def test_n8n_code_node_limits_reach_the_op() -> None:
    workflow = _code_node_workflow(
        '{"image":"my/lambda:1","timeout-s":1800,"memory-mb":4096}'
    )
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    spec = parse_n8n_payload(payload)["graph"]
    graph = Graph.from_entries(spec)
    from lumilake_server.ops import LambdaOp as _LambdaOp

    (op,) = [o for o in graph.iter_ops() if isinstance(o, _LambdaOp)]
    assert op.spec.timeout_s == 1800
    assert op.spec.memory_mb == 4096


def test_n8n_code_node_rejects_a_bad_timeout() -> None:
    workflow = _code_node_workflow('{"timeout-s": "long"}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="timeout-s"):
        parse_n8n_payload(payload)


def test_n8n_code_node_timeout_without_image_is_capped() -> None:
    workflow = _code_node_workflow('{"timeout-s": 1800}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="timeout_s"):
        Graph.from_entries(parse_n8n_payload(payload)["graph"])


def test_n8n_code_node_rejects_a_bad_expected_runtime() -> None:
    workflow = _code_node_workflow('{"expected-runtime-s": "soon"}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="expected-runtime-s"):
        parse_n8n_payload(payload)


def test_n8n_code_node_cache_reaches_the_op() -> None:
    workflow = _code_node_workflow('{"cache": true}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    spec = parse_n8n_payload(payload)["graph"]
    graph = Graph.from_entries(spec)
    from lumilake_server.ops import LambdaOp as _LambdaOp

    (op,) = [o for o in graph.iter_ops() if isinstance(o, _LambdaOp)]
    assert op.spec.cache is True


def test_n8n_code_node_rejects_a_non_bool_cache() -> None:
    workflow = _code_node_workflow('{"cache": "yes"}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="cache"):
        parse_n8n_payload(payload)


def test_n8n_code_node_sample_value_reaches_the_op() -> None:
    workflow = _code_node_workflow('{"sample-value": "K-123"}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    spec = parse_n8n_payload(payload)["graph"]
    graph = Graph.from_entries(spec)
    from lumilake_server.ops import LambdaOp as _LambdaOp

    (op,) = [o for o in graph.iter_ops() if isinstance(o, _LambdaOp)]
    assert op.sample_value == "K-123"


def test_n8n_code_node_rejects_a_null_sample_value() -> None:
    workflow = _code_node_workflow('{"sample-value": null}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="Code"):
        parse_n8n_payload(payload)


def test_n8n_code_node_rejects_an_empty_image() -> None:
    workflow = _code_node_workflow('{"image":"  "}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="image"):
        parse_n8n_payload(payload)


def test_n8n_code_node_is_output_emits_output_op() -> None:
    workflow = _code_node_workflow(
        '{"is-output": true, "output-field": "selected_papers"}'
    )
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    spec = parse_n8n_payload(payload)["graph"]
    graph = Graph.from_entries(spec)
    output_ops = list(graph.iter_ops(OutputOp))
    assert len(output_ops) == 1
    assert output_ops[0].spec.name == "selected_papers"


def test_n8n_code_node_is_output_maps_through_runtime_builder() -> None:
    workflow = _code_node_workflow(
        '{"is-output": true, "output-field": "selected_papers"}'
    )
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    spec = parse_n8n_payload(payload)["graph"]
    graph = Graph.from_entries(spec)
    compiled = graph.compile(**spec.inputs)
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    from lumilake_server.ops import LambdaOp as _LambdaOp

    (lambda_op,) = [o for o in graph.iter_ops() if isinstance(o, _LambdaOp)]
    assert runtime_graph.output_node_map[lambda_op.id] == "selected_papers"


def test_n8n_code_node_rejects_duplicate_output_name() -> None:
    workflow = {
        "nodes": [
            {
                "parameters": {},
                "type": N8N_CHAT_TRIGGER,
                "name": "Input",
                "id": "input-node",
                "typeVersion": 1,
            },
            {
                "parameters": {"pythonCode": "return 'a'"},
                "type": "n8n-nodes-base.code",
                "name": "First",
                "id": "first-node",
                "typeVersion": 1,
                "notes": '{"is-output": true, "output-field": "result"}',
            },
            {
                "parameters": {"pythonCode": "return 'b'"},
                "type": "n8n-nodes-base.code",
                "name": "Second",
                "id": "second-node",
                "typeVersion": 1,
                "notes": '{"is-output": true, "output-field": "result"}',
            },
        ],
        "connections": {
            "Input": {
                "main": [
                    [{"node": "First", "type": "main", "index": 0}],
                    [{"node": "Second", "type": "main", "index": 0}],
                ]
            }
        },
    }
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="Duplicate output name 'result'"):
        parse_n8n_payload(payload)


def test_n8n_code_node_is_output_defaults_to_node_name() -> None:
    workflow = _code_node_workflow('{"is-output": true}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    spec = parse_n8n_payload(payload)["graph"]
    graph = Graph.from_entries(spec)
    output_ops = list(graph.iter_ops(OutputOp))
    assert len(output_ops) == 1
    assert output_ops[0].spec.name == "Code"


def test_n8n_code_node_rejects_a_non_bool_is_output() -> None:
    workflow = _code_node_workflow('{"is-output": "yes"}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="is-output"):
        parse_n8n_payload(payload)


def test_n8n_code_node_rejects_an_empty_output_field() -> None:
    workflow = _code_node_workflow('{"is-output": true, "output-field": "  "}')
    payload = {
        "graphs": [
            {"name": "graph", "workflow": workflow, "inputs": {"Input": ["NVDA"]}}
        ]
    }
    with pytest.raises(ValueError, match="output-field"):
        parse_n8n_payload(payload)


def test_rowwise_prompt_escapes_literal_braces() -> None:
    """A rowwise prompt with a literal JSON example renders verbatim."""
    template = _build_rowwise_prompt_content(
        "Return JSON like {\"population\": 5} for {{ $('SQL').item.synopsis }}"
    )
    rendered = template.format_map({"synopsis": "the value"})
    assert rendered == 'Return JSON like {"population": 5} for the value'


def test_prompt_content_escapes_literal_braces_with_ref() -> None:
    """A non-rowwise prompt with a ref and a JSON example renders verbatim."""
    content, extra_ops = _build_prompt_content(
        "Return JSON like {\"population\": 5} for {{ $('SQL') }}",
        node_name="Chain",
        op_ids={"SQL": "op_sql"},
        upstream_main=None,
        scope="g0",
    )
    assert len(extra_ops) == 1
    fmt_op = extra_ops[0]
    assert isinstance(fmt_op, FormatOpEntry)
    rendered = fmt_op.template.format(**fmt_op.format_kwargs)
    assert rendered == 'Return JSON like {"population": 5} for op_sql'


def test_prompt_content_no_ref_escapes_literal_braces() -> None:
    """A no-ref prompt is a graph_template message, so literal braces are
    escaped and the message renders verbatim via format_map."""
    text = 'Return JSON like {"population": 5}'
    content, extra_ops = _build_prompt_content(
        text,
        node_name="Chain",
        op_ids={},
        upstream_main=None,
        scope="g0",
    )
    assert extra_ops == []
    assert content == 'Return JSON like {{"population": 5}}'
    assert content.format_map({}) == text


def test_prompt_content_no_ref_unescaped_when_not_format_rendered() -> None:
    """Image-generation content is not format-rendered, so it stays verbatim."""
    text = 'Return JSON like {"population": 5}'
    content, extra_ops = _build_prompt_content(
        text,
        node_name="Chain",
        op_ids={},
        upstream_main=None,
        scope="g0",
        escape=False,
    )
    assert extra_ops == []
    assert content == text


def test_prompt_content_image_ref_escapes_literal_braces() -> None:
    """An image-generation prompt with a ref and literal JSON braces escapes
    the braces, so the FormatOp renders without a KeyError."""
    content, extra_ops = _build_prompt_content(
        'Draw {"kind": "chart"} from {{ $(\'Render Prompt\') }}',
        node_name="Chain",
        op_ids={"Render Prompt": "op_render"},
        upstream_main=None,
        scope="g0",
        escape=False,
    )
    assert len(extra_ops) == 1
    fmt_op = extra_ops[0]
    assert isinstance(fmt_op, FormatOpEntry)
    rendered = fmt_op.template.format(**fmt_op.format_kwargs)
    assert rendered == 'Draw {"kind": "chart"} from op_render'


def test_prompt_content_image_ref_escapes_literal_df() -> None:
    """An image-generation prompt with a ref and a literal {df} escapes it,
    so the FormatOp renders without a KeyError for 'df'."""
    content, extra_ops = _build_prompt_content(
        "Draw {df} from {{ $('Render Prompt') }}",
        node_name="Chain",
        op_ids={"Render Prompt": "op_render"},
        upstream_main=None,
        scope="g0",
        escape=False,
    )
    assert len(extra_ops) == 1
    fmt_op = extra_ops[0]
    assert isinstance(fmt_op, FormatOpEntry)
    rendered = fmt_op.template.format(**fmt_op.format_kwargs)
    assert rendered == "Draw {df} from op_render"


def test_prompt_content_literal_df_escaped_with_ref() -> None:
    """A literal {df} in a non-aggregate prompt is escaped, so the FormatOp
    renders without a KeyError for 'df'."""
    content, extra_ops = _build_prompt_content(
        "Use the literal token {df}; context: {{ $('SQL') }}",
        node_name="Chain",
        op_ids={"SQL": "op_sql"},
        upstream_main=None,
        scope="g0",
    )
    assert len(extra_ops) == 1
    fmt_op = extra_ops[0]
    assert isinstance(fmt_op, FormatOpEntry)
    rendered = fmt_op.template.format(**fmt_op.format_kwargs)
    assert rendered == "Use the literal token {df}; context: op_sql"


def test_aggregate_prompt_escapes_literal_braces() -> None:
    """An aggregate prompt with a JSON example and a table ref renders
    verbatim through the graph_template message format_map."""
    prompt = (
        'Summarize the table and return JSON {"population": 5}.\n'
        "```table\nsummary: {{ $('SQL').item.summary }}\n```"
    )
    aggregate_prompt, table_spec = _build_aggregate_prompt_content(
        prompt,
        op_ids={"SQL": "op_sql"},
        upstream_main=None,
        node_map={
            "SQL": read_node(
                {"name": "SQL", "type": N8N_POSTGRES_NODE, "parameters": {}}
            )
        },
    )
    assert table_spec
    rendered = aggregate_prompt.format_map({"df": '{"summary": "the value"}'})
    assert rendered == (
        'Summarize the table and return JSON {"population": 5}.\n'
        '{"summary": "the value"}'
    )


def test_aggregate_prompt_no_table_escapes_literal_braces() -> None:
    """An aggregate prompt without a table block is still a graph_template
    message and escapes literal braces."""
    aggregate_prompt, table_spec = _build_aggregate_prompt_content(
        'Return JSON {"population": 5}',
        op_ids={},
        upstream_main=None,
        node_map={},
    )
    assert table_spec == []
    assert aggregate_prompt == 'Return JSON {{"population": 5}}'
    assert aggregate_prompt.format_map({}) == 'Return JSON {"population": 5}'


def test_prompt_content_field_ref_records_runtime_path() -> None:
    """A plain prompt field ref keeps the field path on the FormatOp."""
    content, extra_ops = _build_prompt_content(
        "Q: {{ $('Protocol Details').item.question }}",
        node_name="Chain",
        op_ids={"Protocol Details": "op_pd"},
        upstream_main=None,
        scope="g0",
    )
    assert len(extra_ops) == 1
    fmt_op = extra_ops[0]
    assert isinstance(fmt_op, FormatOpEntry)
    assert fmt_op.format_kwargs == {"ref0": "op_pd"}
    assert fmt_op.format_paths == {"ref0": "items.output.question"}
    assert fmt_op.template == "Q: {ref0}"


def test_prompt_content_item_output_field_ref_records_runtime_path() -> None:
    """An ``item.output.<field>`` ref binds the field path, not a doubled
    ``output`` segment."""
    content, extra_ops = _build_prompt_content(
        "Q: {{ $('Criteria Parser').item.output.population }}",
        node_name="Chain",
        op_ids={"Criteria Parser": "op_cp"},
        upstream_main=None,
        scope="g0",
    )
    assert len(extra_ops) == 1
    fmt_op = extra_ops[0]
    assert isinstance(fmt_op, FormatOpEntry)
    assert fmt_op.format_kwargs == {"ref0": "op_cp"}
    assert fmt_op.format_paths == {"ref0": "items.output.population"}
    assert fmt_op.template == "Q: {ref0}"


def test_prompt_content_whole_item_ref_has_no_path() -> None:
    """A whole-item ref keeps today's FormatOp behaviour with no field path."""
    content, extra_ops = _build_prompt_content(
        "Q: {{ $('Protocol Details').item }}",
        node_name="Chain",
        op_ids={"Protocol Details": "op_pd"},
        upstream_main=None,
        scope="g0",
    )
    assert len(extra_ops) == 1
    fmt_op = extra_ops[0]
    assert isinstance(fmt_op, FormatOpEntry)
    assert fmt_op.format_kwargs == {"ref0": "op_pd"}
    assert fmt_op.format_paths == {}


def _chain_context(
    incoming: dict[str, list[Connection]],
    node_map: dict[str, N8nNode],
    op_ids: dict[str, str],
    inputs: dict[str, list[str]],
    model_specs: dict[str, ModelSpec],
    scope: str,
) -> OpContext:
    return OpContext(
        scope=scope,
        inputs=inputs,
        incoming=incoming,
        node_map=node_map,
        op_ids=op_ids,
        model_specs=model_specs,
    )


def _aggregate_chain_node(text: str) -> N8nNode:
    return read_node(
        {
            "parameters": {
                "text": text,
                "messages": {"messageValues": []},
            },
            "type": "@n8n/n8n-nodes-langchain.chainLlm",
            "name": "Digest",
            "notes": '{"op-type": "text-generation", "mode": "aggregate"}',
        }
    )


def _aggregate_message_content(ops: list[OpEntry]) -> str:
    """The user message content of the aggregate chain's MessageOp."""
    for op in ops:
        if isinstance(op, MessageOpEntry):
            for msg in op.messages:
                if msg.role == "user":
                    return msg.content
    raise AssertionError("no user MessageOp found")


def _render_aggregate_format_ops(
    ops: list[OpEntry],
    df_value: str,
    ref_values: dict[str, str] | None = None,
) -> list[str]:
    """Render every FormatOp in the chain ops the way the runtime does, with
    the aggregate {df} column and any ref columns supplied."""
    rendered = []
    for op in ops:
        if not isinstance(op, FormatOpEntry):
            continue
        kwargs = {**op.format_kwargs, "df": df_value}
        for key, value in (ref_values or {}).items():
            kwargs[key] = value
        rendered.append(op.template.format(**kwargs))
    return rendered


def test_aggregate_chain_no_ref_escapes_once() -> None:
    """An aggregate prompt with a table block but no n8n ref escapes literal
    braces exactly once, so the message renders the JSON literally."""
    node = _aggregate_chain_node(
        'Return JSON {"a": 1}.\n```table\nx: {{ $json.x }}\n```'
    )
    ops, _ = make_ops(
        node,
        _chain_context(
            incoming={
                "Digest": [
                    Connection(type="ai_languageModel", node="Model"),
                ]
            },
            node_map={},
            op_ids={},
            inputs={},
            model_specs={"Model": ModelSpec(config=ModelConfig(model="m"))},
            scope="g0",
        ),
        "Digest",
    )
    content = _aggregate_message_content(ops)
    assert content == 'Return JSON {{"a": 1}}.\n{df}'
    assert content.format_map({"df": '{"x": "v"}'}) == (
        'Return JSON {"a": 1}.\n{"x": "v"}'
    )


def test_aggregate_chain_with_ref_escapes_once() -> None:
    """An aggregate prompt with a table block and an n8n ref escapes literal
    braces once and keeps {df} live, rendering the JSON literally."""
    node = _aggregate_chain_node(
        "Return JSON {\"a\": 1} for {{ $('Stock') }}.\n"
        "```table\nx: {{ $('SQL').item.x }}\n```"
    )
    ops, _ = make_ops(
        node,
        _chain_context(
            incoming={
                "Digest": [
                    Connection(type="ai_languageModel", node="Model"),
                ],
            },
            node_map={
                "SQL": read_node(
                    {"name": "SQL", "type": N8N_POSTGRES_NODE, "parameters": {}}
                )
            },
            op_ids={"Stock": "op_stock", "SQL": "op_sql"},
            inputs={},
            model_specs={"Model": ModelSpec(config=ModelConfig(model="m"))},
            scope="g0",
        ),
        "Digest",
    )
    rendered = _render_aggregate_format_ops(
        ops, df_value='{"x": "v"}', ref_values={"ref0": "NVDA"}
    )
    assert rendered == ['Return JSON {"a": 1} for NVDA.\n{"x": "v"}']


def test_n8n_node_parameters_are_typed() -> None:
    """Each node's parameters reach its model; a bad field names the node."""

    def _payload(code: object) -> dict:
        workflow = {
            "nodes": [
                {
                    "parameters": {"options": {}},
                    "type": N8N_CHAT_TRIGGER,
                    "name": "Input",
                },
                {
                    "parameters": {"pythonCode": code},
                    "type": "n8n-nodes-base.code",
                    "name": "Code",
                    "notes": '{"is-output": true}',
                },
            ],
            "connections": {
                "Input": {"main": [[{"node": "Code", "type": "main", "index": 0}]]}
            },
        }
        return {
            "graphs": [{"name": "g", "workflow": workflow, "inputs": {"Input": ["x"]}}]
        }

    parse_n8n_payload(_payload("return 'hi'"))
    with pytest.raises(ValueError, match="n8n node 'Code': parameters[.]pythonCode:"):
        parse_n8n_payload(_payload(5))


def test_n8n_node_parameters_refuse_a_bad_field() -> None:
    """A wrong-typed parameter value names the node and its field."""
    workflow = {
        "nodes": [
            {
                "parameters": {"text": "Find it", "options": "nope"},
                "type": N8N_AGENT_NODE,
                "name": "Agent",
                "notes": '{"schema-scope": "s.t"}',
            }
        ],
        "connections": {},
    }
    payload = {"graphs": [{"name": "g", "workflow": workflow, "inputs": {}}]}
    with pytest.raises(ValueError, match="n8n node 'Agent': parameters[.]options:"):
        parse_n8n_payload(payload)


def test_n8n_notes_are_typed() -> None:
    """A note with a bad JSON body is refused at the envelope."""
    workflow = {
        "nodes": [
            {
                "parameters": {"pythonCode": "return 'x'"},
                "type": "n8n-nodes-base.code",
                "name": "Code",
                "notes": "{not json}",
            }
        ],
        "connections": {},
    }
    payload = {"graphs": [{"name": "g", "workflow": workflow, "inputs": {}}]}
    with pytest.raises(ValueError, match="Invalid JSON in n8n notes"):
        parse_n8n_payload(payload)


def _code_node_with_notes(notes: dict) -> dict:
    workflow = _code_node_workflow(json.dumps(notes))
    workflow["nodes"].insert(
        1,
        {
            "name": "Pre",
            "type": "n8n-nodes-base.code",
            "parameters": {"pythonCode": "return 1"},
        },
    )
    workflow["connections"] = {
        "Input": {"main": [[{"node": "Pre", "type": "main", "index": 0}]]},
        "Pre": {"main": [[{"node": "Code", "type": "main", "index": 0}]]},
    }
    return {"graphs": [{"name": "g", "workflow": workflow, "inputs": {"Input": ["x"]}}]}


def _agent_node_payload(notes: dict, parameters: dict) -> dict:
    node = {
        "name": "A",
        "type": N8N_AGENT_NODE,
        "parameters": parameters,
        "notes": json.dumps(notes),
    }
    return {"graphs": [{"name": "g", "workflow": {"nodes": [node]}}]}


def _chain_with_model_payload(
    chain_notes: dict, model_options: dict, text: str = "Answer."
) -> dict:
    workflow = {
        "nodes": [
            {"name": "Input", "type": N8N_CHAT_TRIGGER, "parameters": {}},
            {
                "name": "Model",
                "type": "@n8n/n8n-nodes-langchain.lmOpenHuggingFaceInference",
                "parameters": {"model": "m1", "options": model_options},
            },
            {
                "name": "Chain",
                "type": "@n8n/n8n-nodes-langchain.chainLlm",
                "parameters": {"text": text, "messages": {"messageValues": []}},
                "notes": json.dumps(chain_notes),
            },
        ],
        "connections": {
            "Input": {"main": [[{"node": "Chain", "type": "main", "index": 0}]]},
            "Model": {
                "ai_languageModel": [
                    [{"node": "Chain", "type": "ai_languageModel", "index": 0}]
                ]
            },
        },
    }
    return {"graphs": [{"name": "g", "workflow": workflow, "inputs": {"Input": ["x"]}}]}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            _chain_with_model_payload(
                {"op-type": "text-generation", "is-output": "true"}, {}
            ),
            "n8n node 'Chain': notes.is-output: Input should be a valid boolean",
        ),
        (
            _chain_with_model_payload(
                {"op-type": "text-generation", "is-output": True, "return-history": 1},
                {},
            ),
            "n8n node 'Chain': notes.return-history: Input should be a valid boolean",
        ),
        (
            _chain_with_model_payload({"op-type": "summarize", "is-output": True}, {}),
            "n8n node 'Chain': notes.op-type: Input should be 'text-generation', "
            "'image-generation' or 'image-understanding'",
        ),
        (
            _chain_with_model_payload(
                {"op-type": "text-generation", "mode": "batch", "is-output": True}, {}
            ),
            "n8n node 'Chain': notes.mode: Input should be 'rowwise' or 'aggregate'",
        ),
        (
            _chain_with_model_payload(
                {"op-type": "text-generation", "is-output": True, "output-field": " "},
                {},
            ),
            "n8n node 'Chain': notes.output-field: must be a non-empty string",
        ),
        (
            _code_node_with_notes({"is-output": True, "input": "C"}),
            "n8n node 'Code': notes.input: Input should be a valid list",
        ),
    ],
    ids=[
        "is-output-string",
        "return-history-number",
        "unknown-op-type",
        "unknown-mode",
        "blank-output-field",
        "code-input-string",
    ],
)
def test_n8n_notes_main_accepted_are_refused(payload: dict, message: str) -> None:
    """A note `main` read loosely is refused, naming the node and the field."""
    with pytest.raises(ValueError) as excinfo:
        parse_n8n_payload(payload)
    assert str(excinfo.value) == message


def test_n8n_max_steps_reads_a_json_integer() -> None:
    """`max-steps` reaches the agent's retrieval spec as a JSON integer."""
    payload = _agent_node_payload({"schema-scope": "s", "max-steps": 3}, {"text": "f"})
    entries = list(parse_n8n_payload(payload)["g"].ops.values())
    (retrieval,) = [entry for entry in entries if isinstance(entry, RetrievalOpEntry)]
    assert retrieval.data_spec.max_steps == 3


def test_n8n_max_tokens_reads_a_json_integer() -> None:
    """`maxTokens` reaches the model config as a JSON integer."""
    payload = _chain_with_model_payload(
        {"op-type": "text-generation"}, {"maxTokens": 10}
    )
    entries = list(parse_n8n_payload(payload)["g"].ops.values())
    (chat,) = [entry for entry in entries if isinstance(entry, ChatOpEntry)]
    assert chat.config.max_tokens == 10


def test_n8n_max_iterations_reads_a_json_integer() -> None:
    """An agent's `maxIterations` sets the same `max_steps` as the note."""
    payload = _agent_node_payload(
        {"schema-scope": "s"}, {"text": "f", "options": {"maxIterations": 5}}
    )
    entries = list(parse_n8n_payload(payload)["g"].ops.values())
    (retrieval,) = [entry for entry in entries if isinstance(entry, RetrievalOpEntry)]
    assert retrieval.data_spec.max_steps == 5


@pytest.mark.parametrize(
    "payload",
    [
        _agent_node_payload({"schema-scope": "s", "max-steps": 0}, {"text": "f"}),
        _agent_node_payload({"schema-scope": "s", "max-steps": "3"}, {"text": "f"}),
        _agent_node_payload({"schema-scope": "s", "max-steps": "=3"}, {"text": "f"}),
        _chain_with_model_payload({"op-type": "text-generation"}, {"maxTokens": 0}),
        _chain_with_model_payload({"op-type": "text-generation"}, {"maxTokens": "10"}),
        _chain_with_model_payload(
            {"op-type": "text-generation"}, {"maxTokens": "={{x}}"}
        ),
        _agent_node_payload(
            {"schema-scope": "s"}, {"text": "f", "options": {"maxIterations": "5"}}
        ),
        _agent_node_payload(
            {"schema-scope": "s"}, {"text": "f", "options": {"maxIterations": 0}}
        ),
        _agent_node_payload(
            {"schema-scope": "s"}, {"text": "f", "options": {"maxIterations": -1}}
        ),
        _agent_node_payload(
            {"schema-scope": "s"}, {"text": "f", "options": {"maxIterations": 2.5}}
        ),
        _agent_node_payload(
            {"schema-scope": "s"}, {"text": "f", "options": {"maxIterations": True}}
        ),
    ],
    ids=[
        "max-steps-zero",
        "max-steps-string",
        "max-steps-expression",
        "maxTokens-zero",
        "maxTokens-string",
        "maxTokens-expression",
        "maxIterations-string",
        "maxIterations-zero",
        "maxIterations-negative",
        "maxIterations-fraction",
        "maxIterations-bool",
    ],
)
def test_n8n_counts_refuse_anything_but_a_positive_json_integer(payload: dict) -> None:
    """A count that is not a positive JSON integer is refused."""
    with pytest.raises(ValueError, match="must be a positive integer"):
        parse_n8n_payload(payload)


def _postgres_select(*, where: dict, notes: dict | None = None) -> RetrievalOpEntry:
    """The one retrieval entry a plain postgres select node lowers to."""
    node = {
        "name": "SQL",
        "type": N8N_POSTGRES_NODE,
        "parameters": {
            "operation": "select",
            "schema": "s",
            "table": "t",
            "options": {"outputColumns": ["alpha", "beta"]},
            "where": where,
        },
    }
    if notes is not None:
        node["notes"] = json.dumps(notes)
    payload = {"graphs": [{"name": "g", "workflow": {"nodes": [node]}}]}
    entries = parse_n8n_payload(payload)["g"].ops.values()
    (retrieval,) = [entry for entry in entries if isinstance(entry, RetrievalOpEntry)]
    return retrieval


def test_n8n_postgres_where_must_be_an_object() -> None:
    """A non-object ``where`` is refused, naming the node and the field."""
    node = {
        "name": "SQL",
        "type": N8N_POSTGRES_NODE,
        "parameters": {"operation": "select", "schema": "s", "table": "t", "where": 3},
    }
    payload = {"graphs": [{"name": "g", "workflow": {"nodes": [node]}}]}
    with pytest.raises(
        ValueError, match="n8n node 'SQL': parameters.where: must be an object"
    ):
        parse_n8n_payload(payload)


def test_n8n_postgres_select_columns_keep_order_without_duplicates() -> None:
    """Two output columns and a filter column select each column once, in order."""
    retrieval = _postgres_select(
        where={
            "values": [
                {"column": "beta", "value": "x"},
                {"column": "gamma", "value": "y"},
            ]
        },
        notes={"rows": "one"},
    )
    assert retrieval.data_spec.template == (
        "SELECT alpha, beta, gamma FROM s.t WHERE beta = 'x' AND gamma = 'y'"
    )


_CODE_NODE = {
    "name": "C",
    "type": "n8n-nodes-base.code",
    "parameters": {"pythonCode": "return 1"},
}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "n8n payload must contain 'graphs' list"),
        ({"graphs": 5}, "n8n payload must contain 'graphs' list"),
        ({"graphs": [1]}, "each graph must be an object"),
        ({"graphs": [{"name": "g"}]}, "graph 0 missing workflow json"),
        ({"graphs": [{"workflow": None}]}, "graph 0 missing workflow json"),
        (
            {
                "graphs": [
                    {
                        "graph": {
                            "nodes": [{"type": "n8n-nodes-base.code", "parameters": {}}]
                        }
                    }
                ]
            },
            "n8n node 'node 0': name: Field required",
        ),
        (
            {"graphs": [{"workflow": {"nodes": []}, "inputs": 5}]},
            "graph 0 inputs must be an object",
        ),
        (
            {"graphs": [{"workflow": {"nodes": []}, "inputs": {"k": [1]}}]},
            "graph 0 inputs must be an object",
        ),
        ({"graphs": [{"workflow": {}}]}, "n8n workflow must contain nodes list"),
        (
            {"graphs": [{"workflow": {"nodes": "x"}}]},
            "n8n workflow must contain nodes list",
        ),
        (
            {"graphs": [{"workflow": {"nodes": [], "connections": 5}}]},
            "n8n workflow connections must be an object",
        ),
        (
            {"graphs": [{"workflow": {"nodes": [5]}}]},
            "n8n nodes must be objects",
        ),
        (
            {"graphs": [{"workflow": {"nodes": [_CODE_NODE, _CODE_NODE]}}]},
            "Duplicate node name: C",
        ),
        (
            {
                "graphs": [
                    {
                        "workflow": {
                            "nodes": [
                                {
                                    "name": "X",
                                    "type": "n8n-nodes-base.x",
                                    "parameters": {},
                                }
                            ]
                        }
                    }
                ]
            },
            "Unsupported n8n node types: ['X']",
        ),
    ],
    ids=[
        "no-graphs",
        "graphs-not-list",
        "graph-not-object",
        "missing-workflow",
        "workflow-null",
        "node-unnamed-under-alias",
        "inputs-not-object",
        "inputs-deep",
        "nodes-missing",
        "nodes-not-list",
        "connections-not-object",
        "node-not-object",
        "duplicate-name",
        "unsupported-type",
    ],
)
def test_n8n_envelope_refusals(payload: dict, message: str) -> None:
    """Each envelope refusal's message, the index from the error location."""
    with pytest.raises(ValueError) as excinfo:
        parse_n8n_payload(payload)
    assert str(excinfo.value) == message


def test_n8n_non_object_source_group_is_skipped() -> None:
    """A source group that is not an object is skipped, as on main."""
    workflow = {
        "nodes": [
            {"name": "Input", "type": N8N_CHAT_TRIGGER, "parameters": {}},
            {
                "name": "Code",
                "type": "n8n-nodes-base.code",
                "parameters": {"pythonCode": "return 'hi'"},
                "notes": '{"is-output": true}',
            },
        ],
        "connections": {
            "Input": {"main": [[{"node": "Code", "type": "main", "index": 0}]]},
            "Ghost": [],
            "Phantom": None,
        },
    }
    payload = {
        "graphs": [{"name": "g", "workflow": workflow, "inputs": {"Input": ["x"]}}]
    }
    spec = parse_n8n_payload(payload)["g"]
    code_op = next(op for op in spec.ops.values() if op.op == "LambdaOp")
    input_op = next(op for op in spec.ops.values() if op.op == "InputOp")
    assert code_op.inputs == [input_op.id]
    assert Graph.from_entries(spec) is not None


def test_n8n_connection_slot_shapes_are_read_typed() -> None:
    """A null output slot, a null edge and a malformed edge carry no connection."""
    workflow = {
        "nodes": [
            {"name": "Input", "type": N8N_CHAT_TRIGGER, "parameters": {}},
            {
                "name": "Code",
                "type": "n8n-nodes-base.code",
                "parameters": {"pythonCode": "return 'hi'"},
                "notes": '{"is-output": true}',
            },
        ],
        "connections": {
            "Input": {
                "main": [
                    [{"node": "Code", "type": "main", "index": 0}, None, 5],
                    None,
                ]
            },
            "Ghost": {"main": None},
        },
    }
    payload = {
        "graphs": [{"name": "g", "workflow": workflow, "inputs": {"Input": ["x"]}}]
    }
    spec = parse_n8n_payload(payload)["g"]
    code_op = next(op for op in spec.ops.values() if op.op == "LambdaOp")
    input_op = next(op for op in spec.ops.values() if op.op == "InputOp")
    assert code_op.inputs == [input_op.id]
