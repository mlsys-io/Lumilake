"""Router expansion and template-driven rounds through the production path."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    DataFrame,
    ExpandOnEmpty,
    PlanKind,
    PythonData,
    PythonMode,
    ReduceOnFail,
)
from lumilake_server.dynamic import driver
from lumilake_server.dynamic.driver import DriverProtocolError, resolve_subgraph
from lumilake_server.dynamic.library import read_library
from lumilake_server.dynamic.spec import DynamicSpec
from lumilake_server.dynamic.template import (
    DriverTemplate,
    archived_element_count,
    plan_for_round,
    stop_export,
    template_referenced,
    validate_template,
)
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.common import make_id
from lumilake_server.parser.constructs import (
    DocumentOp,
    DocumentOpKindField,
    LambdaDoc,
    RouterOp,
)
from lumilake_server.parser.routers import expand_routers
from lumilake_server.runtime import python_step, router_step
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from lumilake_server.runtime.runtime_graph.graph import make_node_prefix
from lumilake_server.runtime.runtime_graph.outputs import OpOutput, OutputKind
from lumilake_server.runtime.runtime_ops import RuntimeOp
from tests.support.workflows import compile_yaml

_ROWS = [
    {"case_id": "a", "text": "hello"},
    {"case_id": "b", "text": "DIAGNOSIS READY: flu"},
    {"case_id": "c", "text": "REQUEST TEST: cbc"},
    {"case_id": "d", "text": "REQUEST TEST"},
]


def _router(**extra: Any) -> dict[str, Any]:
    return {
        "id": "route",
        "op": "RouterOp",
        "inputs": ["norm"],
        "path": "text",
        "default_branch": "patient",
        "rules": [
            {"branch": "diagnose", "match": "contains", "value": "DIAGNOSIS READY"},
            {"branch": "test", "match": "contains", "value": "REQUEST TEST"},
        ],
        **extra,
    }


_DOC: TypeAdapter[DocumentOp] = TypeAdapter(DocumentOpKindField)


def _document(entry: dict[str, Any]) -> RouterOp:
    """One router fixture validated as the document op it is."""
    op = _DOC.validate_python(entry)
    assert isinstance(op, RouterOp)
    return op


def _branch_docs(ops: Sequence[DocumentOp]) -> list[LambdaDoc]:
    """Each expanded branch as its Lambda document."""
    docs: list[LambdaDoc] = []
    for op in ops:
        assert isinstance(op, LambdaDoc)
        docs.append(op)
    return docs


def _branch_rows(
    tmp_path: Path, entry: dict[str, Any], branch_id: str, column: list[Any]
) -> list[Any]:
    """Run a branch's list step over ``column`` as JSON text."""
    branch = next(
        item for item in expand_routers([_document(entry)]) if item.id == branch_id
    )
    assert isinstance(branch, LambdaDoc)
    op = branch
    plan = [
        ColumnPlanEntry(kind=PlanKind.LITERAL, values=[json.dumps(v) for v in column])
    ]
    code = python_step.wrapper_source(
        op.id,
        op.fn_name,
        op.code,
        plan,
        ReduceOnFail.FAIL_GROUP,
        ExpandOnEmpty.DROP,
        PythonMode.LIST,
    )
    mount = tmp_path / "runtime.py"
    mount.write_bytes(python_step.runtime_blob().body)
    namespace: dict[str, Any] = {}
    exec(code.replace(python_step.TASK_RUNTIME_MOUNT, str(mount)), namespace)
    return [i["output"] for i in namespace["main"]({})["items"]]


def test_expand_routers_emits_one_list_lambda_per_branch() -> None:
    ops = _branch_docs(expand_routers([_document(_router())]))
    for op in ops:
        assert (op.op, op.mode, op.inputs) == ("LambdaOp", "list", ["norm"])
    assert [op.id for op in ops] == [
        "route.patient",
        "route.diagnose",
        "route.test",
    ]
    assert [op.clears_markers for op in ops] == [True, True, True]
    error = _branch_docs(expand_routers([_document(_router(error_branch=True))]))
    assert [op.clears_markers for op in error] == [True, True, True, False]


def test_branch_keeps_its_rule_rows_and_the_default_takes_the_rest(
    tmp_path: Path,
) -> None:
    for branch_id, expected in (
        ("route.patient", ["a"]),
        ("route.diagnose", ["b"]),
        ("route.test", ["c", "d"]),
    ):
        got = _branch_rows(tmp_path, _router(), branch_id, list(_ROWS))
        assert [row["case_id"] for row in got] == expected
    # A wrapped whole list is unwrapped by the same decoder.
    assert _branch_rows(tmp_path, _router(), "route.patient", [_ROWS])[0] == _ROWS[0]
    assert _branch_rows(tmp_path, _router(), "route.patient", []) == []


def test_a_text_row_mentioning_the_marker_key_keeps_its_own_branch(
    tmp_path: Path,
) -> None:
    # Only an object whose sole key is `_fail` is a marker, and `error` is a branch name
    # only when the op declares the branch.
    rows = [{"case_id": "e", "text": 'the field "_fail" is reserved'}]
    field = [{"case_id": "f", "text": "x", "_fail": "a user field"}]
    for row in (*rows, *field):
        assert _branch_rows(tmp_path, _router(), "route.patient", [row]) == [row]
    rule = [{"branch": "error", "match": "equals", "value": "1"}]
    expand_routers([_document(_router(rules=rule))])
    with pytest.raises(ValueError, match="error"):
        expand_routers([_document(_router(rules=rule, error_branch=True))])


_EMPTY_RULE: list[dict[str, Any]] = [{"branch": "no_ret", "match": "empty"}]
_EMPTY_ROWS: list[tuple[str, Any]] = [
    ("null", None),
    ("blank", ""),
    ("list", []),
    ("map", {}),
    ("null-text", "null"),
    ("full", "q"),
]


def test_an_empty_rule_refuses_a_value() -> None:
    rule = {"branch": "no_ret", "match": "empty", "value": "x"}
    with pytest.raises(ValueError, match="branch 'no_ret'.*takes no value"):
        expand_routers([_document(_router(rules=[rule]))])


def test_an_empty_rule_routes_null_blank_and_empty_containers_only(
    tmp_path: Path,
) -> None:
    router = _router(rules=_EMPTY_RULE, default_branch="ret")
    column = [{"case_id": n, "text": t} for n, t in _EMPTY_ROWS]
    got = _branch_rows(tmp_path, router, "route.no_ret", column)
    assert [row["case_id"] for row in got] == ["null", "blank", "list", "map"]
    rest = _branch_rows(tmp_path, router, "route.ret", column)
    assert [row["case_id"] for row in rest] == ["null-text", "full"]


def test_a_row_missing_an_empty_rule_path_fails_naming_the_part(
    tmp_path: Path,
) -> None:
    router = _router(path="ctx.question", rules=_EMPTY_RULE, default_branch="ret")
    with pytest.raises(ValueError, match=r"route\.no_ret row has no 'question'"):
        _branch_rows(tmp_path, router, "route.no_ret", [{"ctx": {}}])


def test_router_rejects_a_default_rule_a_second_input_and_twin_branches() -> None:
    with pytest.raises(ValueError, match="default branch"):
        expand_routers([_document(_router(default_branch="diagnose"))])
    with pytest.raises(ValueError, match="exactly one input"):
        expand_routers([_document(_router(inputs=[]))])
    twin = [{"branch": "x", "match": "equals", "value": "1"}] * 2
    with pytest.raises(ValueError, match="branches must be unique"):
        expand_routers([_document(_router(rules=twin))])


def test_router_expands_before_the_graph_is_built() -> None:
    workflow = {
        "name": "r",
        "inputs": {"Symbols": ["x"]},
        "ops": [
            {
                "id": "norm",
                "op": "LambdaOp",
                "mode": "list",
                "inputs": ["Symbols"],
                "fn_name": "norm",
                "code": "def norm(c):\n    return c[0]\n",
            },
            _router(),
            {
                "id": "turn",
                "op": "LambdaOp",
                "mode": "list",
                "inputs": ["route.test"],
                "fn_name": "turn",
                "code": "def turn(c):\n    return c[0]\n",
            },
        ],
        "outputs": [{"name": "out", "ref": "turn"}],
    }
    graph = parse_yaml_payload(workflow)["r"].ops
    kinds = [node.op for node in graph.values()]
    assert "RouterOp" not in kinds and kinds.count("LambdaOp") == 3
    (test_branch,) = [op_id for op_id in graph if "route_test" in op_id]
    assert not [
        op_id
        for op_id in graph
        if "route_patient" in op_id or "route_diagnose" in op_id
    ]
    turn = next(node for node in graph.values() if "turn" in node.id)
    assert turn.inputs == [test_branch]


def _state(op_id: str, inputs: list[str], **extra: Any) -> dict[str, Any]:
    return {
        "id": op_id,
        "op": "LambdaOp",
        "inputs": inputs,
        "mode": "list",
        "fn_name": "state",
        "code": "def state(c):\n    return c[0]\n",
        **extra,
    }


def _spec(first: list[dict[str, Any]], next_ops: list[dict[str, Any]]) -> DynamicSpec:
    return DynamicSpec.model_validate(
        {
            "type": "dynamic",
            "goal": "g",
            "driver": {
                "model": "m",
                "template": {
                    "first": {"ops": first, "export": ["Live_r{{round}}"]},
                    "next": {"ops": next_ops, "export": ["Live_r{{round}}"]},
                    "stop_when_empty": "Live_r{{prev}}",
                },
            },
        }
    )


def test_template_renders_the_round_suffix_and_the_stop_export() -> None:
    echo = _state("Live_r{{round}}", ["Symbols"], code="# {{round}}\ndef echo(c):\n")
    template = _spec(
        [echo],
        [_state("Live_r{{round}}", ["Live_r{{prev}}"])],
    ).driver.template
    assert template is not None
    (op,) = plan_for_round(template, 1).ops
    assert plan_for_round(template, 1).export == ["Live_r0"]
    assert plan_for_round(template, 2).ops[0].inputs == ["Live_r0"]
    assert (stop_export(template, 2), stop_export(template, 3)) == (
        "Live_r0",
        "Live_r1",
    )
    # Whichever text a Lambda carries is Python source, not a template.
    assert isinstance(op, LambdaDoc)
    assert (op.id, op.code) == ("Live_r0", "# 0\ndef echo(c):\n")


def test_a_template_round_may_hold_a_router_with_a_rendered_id() -> None:
    # The body is authored, so rendering makes `{{round}}` a valid id.
    state = _state("Live_r{{round}}", ["Symbols"])
    router = {
        "id": "route_r{{round}}",
        "op": "RouterOp",
        "inputs": ["Live_r{{round}}"],
        "path": "kind",
        "default_branch": "ok",
        "rules": [{"branch": "no", "match": "equals", "value": "no"}],
    }
    spec = _spec([state, router], [_state("Live_r{{round}}", ["Live_r{{prev}}"])])
    template = spec.driver.template
    assert template is not None
    plan = plan_for_round(template, 1)
    assert [op.id for op in plan.ops] == ["Live_r0", "route_r0"]
    assert plan_for_round(template, 2).ops[0].inputs == ["Live_r0"]
    validate_template(template, None, max_nodes_per_round=8, max_rounds=10)


def test_a_template_whose_third_round_reads_an_undefined_id_is_refused() -> None:
    # Round 3 is the first round in which `next` reads its own previous round:
    # `Live_r{{prev}}` there is round 2's `Live_r1`, which `next` never defines.
    template = DriverTemplate.model_validate(
        {
            "first": {
                "ops": [
                    {"id": "S_r{{round}}", "op": "DataOp", "data": ["x"]},
                    _state("Y_r{{round}}", ["S_r{{round}}"]),
                    _state("Live_r{{round}}", ["Y_r{{round}}"]),
                ],
                "export": ["Live_r{{round}}", "Y_r{{round}}"],
            },
            "next": {
                "ops": [_state("Live_r{{round}}", ["Live_r{{prev}}", "Y_r{{prev}}"])],
                "export": ["Live_r{{round}}"],
            },
            "stop_when_empty": "Live_r{{prev}}",
        }
    )
    with pytest.raises(DriverProtocolError, match=r"references unknown node id 'Y_r1'"):
        validate_template(template, None, max_nodes_per_round=32, max_rounds=10)


def test_the_planner_library_block_prints_values_and_the_binding_hint() -> None:
    library = read_library(
        {
            "T": {
                "op": "DataRetrievalOp",
                "data_spec": {
                    "type": "lumid",
                    "mode": "sql",
                    "rows": "one",
                    "template": "select 1",
                    "param_bindings": [{"label": "a", "input": 0}],
                },
            }
        }
    )
    prompt = driver.system_message(
        goal="g", observations=[], topology=[], threshold=None, library=library
    )
    assert "'type': 'lumid', 'mode': 'sql', 'rows': 'one'" in prompt
    assert "Its inputs wire its declared param slots in order" in prompt


def test_template_and_api_are_mutually_exclusive() -> None:
    body = _spec([_state("Live_r{{round}}", ["Symbols"])], []).model_dump()
    body["driver"]["api"] = {"url": "http://planner.test"}
    with pytest.raises(ValidationError, match="mutually exclusive"):
        DynamicSpec.model_validate(body)


def test_dynamic_api_accepts_no_concurrency() -> None:
    body = _spec([_state("Live_r{{round}}", ["Symbols"])], []).model_dump()
    del body["driver"]["template"]
    body["driver"]["api"] = {"url": "http://planner.test", "concurrency": 4}
    with pytest.raises(ValidationError, match="does not take 'concurrency'"):
        DynamicSpec.model_validate(body)


def test_dynamic_api_requires_a_url() -> None:
    body = _spec([_state("Live_r{{round}}", ["Symbols"])], []).model_dump()
    del body["driver"]["template"]
    body["driver"]["api"] = {}
    with pytest.raises(ValidationError, match="requires a 'url'"):
        DynamicSpec.model_validate(body)


@pytest.mark.parametrize(
    ("first", "next_ops", "message"),
    [
        (
            [_state("Live_r{{round}}", ["Symbols"], mode="row")],
            [_state("Live_r{{round}}", ["Symbols"])],
            "list, expand or reduce",
        ),
        (
            [_state("Live_r{{round}}", ["Symbols"])],
            [_state("Live_r{{round}}", ["Symbols"], mode="row")],
            "list, expand or reduce",
        ),
        (
            [
                {
                    "id": "Live_r{{round}}",
                    "op": "DataRetrievalOp",
                    "inputs": ["Symbols"],
                    "data_spec": {"type": "lumid", "mode": "sql", "rows": "one"},
                }
            ],
            [_state("Live_r{{round}}", ["Symbols"])],
            "must be a LambdaOp",
        ),
        (
            [_state("Other_r{{round}}", ["Symbols"])],
            [_state("Live_r{{round}}", ["Symbols"])],
            "exported",
        ),
    ],
    ids=["first-row", "next-row", "retrieval", "not-exported"],
)
def test_template_refuses_a_body_at_submit(
    first: list[dict[str, Any]], next_ops: list[dict[str, Any]], message: str
) -> None:
    template = _spec(first, next_ops).driver.template
    assert template is not None
    with pytest.raises((DriverProtocolError, ValueError), match=message):
        validate_template(template, None, max_nodes_per_round=8, max_rounds=10)


def test_template_accepts_a_list_lambda_export_and_counts_its_rows() -> None:
    template = _spec(
        [_state("Live_r{{round}}", ["Symbols"])],
        [_state("Live_r{{round}}", ["Live_r{{prev}}"])],
    ).driver.template
    assert template is not None
    validate_template(template, None, max_nodes_per_round=8, max_rounds=10)
    # A list-mode export archives one item holding the list its step returned.
    assert archived_element_count([{"output": [{"case_id": 1}, {"case_id": 2}]}]) == 2
    assert archived_element_count([{"output": []}]) == 0


def _merged(op_id: str, inputs: list[str], attach: dict[str, str]) -> dict[str, Any]:
    return {
        "id": op_id,
        "op": "JoinOp",
        "inputs": inputs,
        "by": "case_id",
        "attach": attach,
    }


def test_template_accepts_a_join_as_the_round_export_and_stop_leaf() -> None:
    rounds = [
        _state("Live_r{{round}}", ["Symbols"]),
        _state("Turn_r{{round}}", ["Live_r{{round}}"], mode="row"),
        _merged(
            "Merged_r{{round}}",
            ["Live_r{{round}}", "Turn_r{{round}}"],
            {"note": "Turn_r{{round}}"},
        ),
    ]
    next_ops = [_state("Live_r{{round}}", ["Live_r{{prev}}"]), *rounds[1:]]
    template = _spec(rounds, next_ops).driver.template
    assert template is not None
    template.first.export = ["Merged_r{{round}}"]
    template.next.export = ["Merged_r{{round}}"]
    template.stop_when_empty = "Merged_r{{prev}}"
    validate_template(template, None, max_nodes_per_round=8, max_rounds=10)


def test_partition_lambda_splits_rows_into_every_branch() -> None:
    router = _document(_router(error_branch=True))
    namespace: dict[str, Any] = {}
    code = compile(router_step.partition_source(router), "<partition>", "exec")
    exec(code, namespace)
    branches = namespace["route_partition"]([[*_ROWS, {"_fail": {}}]])["branches"]
    case_ids = {
        branch: [row.get("case_id") for row in rows]
        for branch, rows in branches.items()
    }
    assert case_ids == {
        "patient": ["a"],
        "diagnose": ["b"],
        "test": ["c", "d"],
        "error": [None],
    }


def test_branch_projection_reads_the_partition_result() -> None:
    base_output = OpOutput(
        node="route",
        path="value.items.output",
        row_count=None,
        default_output_path="items.output",
        kind=OutputKind.LIST_LAMBDA,
        one_item_per_row=False,
        needs_flatten=False,
    )
    consumer = "Column 'text' of consumer 'role'"
    branch_output = replace(base_output, branch="patient")
    with pytest.raises(ValueError, match="only 'items.output'"):
        branch_output.read("items.other", consumer)


def _role_op(op_id: str, branch: str, label: str) -> str:
    """One rowwise LLM op reading a single router branch's text column."""
    return f"""  - id: {op_id}
    op: LLMChatOp
    inputs: [Route.{branch}]
    messages: [{{role: user, content: "{label}"}}]
    config: {{model: test/model}}
    rowwise_template: "{{{{text}}}}"
    rowwise_columns:
      - {{label: text, node: Route.{branch}, path: items.output.text}}
"""


def _role_graph(outputs: str = "") -> RuntimeGraph:
    norm = "def norm(c):\\n    return [json.loads(v) for v in c[0]]"
    rows = ['{"case_id":"a","text":"hello"}', '{"case_id":"b","text":"REQUEST TEST"}']
    role_ops = _role_op("Patient", "patient", "p") + _role_op("Test", "test", "t")
    workflow_yaml = f"""\
name: r
inputs:
  Rows: {rows!r}
ops:
  - id: Norm
    op: LambdaOp
    mode: list
    inputs: [Rows]
    fn_name: norm
    code: "{norm}"
  - id: Route
    op: RouterOp
    inputs: [Norm]
    path: text
    default_branch: patient
    rules:
      - {{branch: test, match: contains, value: "REQUEST TEST"}}
{role_ops}  - id: Merge
    op: JoinOp
    inputs: [Norm, Route.patient, Patient, Route.test, Test]
    by: case_id
    attach: {{p: Patient, t: Test}}
outputs: {outputs or '[{name: out, ref: Merge}]'}
"""
    return RuntimeGraphBuilder().build(compile_yaml(workflow_yaml))


def _node_of(graph: RuntimeGraph, op_id: str) -> RuntimeOp:
    """The first runtime node lowered from one workflow op."""
    return next(node for node in graph.nodes.values() if f"_{op_id}_" in node.node_id)


def test_sibling_roles_bind_one_partition_with_branch_projections() -> None:
    graph = _role_graph()
    (partition_id,) = [node_id for node_id in graph.nodes if "_Route_" in node_id]
    partition = graph.nodes[partition_id]
    patient = _node_of(graph, "Patient")
    test = _node_of(graph, "Test")
    assert isinstance(partition.data_spec, PythonData)
    assert partition.data_spec.mode is PythonMode.LIST
    assert partition.data_spec.fn_name == "route_partition"
    assert partition.data_spec.partition
    assert patient.dependencies == test.dependencies == (partition_id,)
    assert isinstance(patient.data_spec, DataFrame)
    assert [column.path for column in patient.data_spec.columns] == [
        "value.branches.patient.text"
    ]
    assert isinstance(test.data_spec, DataFrame)
    assert [column.path for column in test.data_spec.columns] == [
        "value.branches.test.text"
    ]
    merge = _node_of(graph, "Merge")
    assert isinstance(merge.data_spec, PythonData)
    assert [entry.branch for entry in merge.data_spec.plan if entry.branch] == [
        "patient",
        "test",
        "patient",
        "test",
    ]
    mapped = {
        op_id: runtime_ids
        for op_id, runtime_ids in graph.dsl_to_runtime.items()
        if "_Route_" in op_id
    }
    assert len(mapped) == 2
    assert all(runtime_ids == [partition_id] for runtime_ids in mapped.values())
    assert partition_id not in graph.dsl_to_runtime
    flowmesh_node = next(
        node for node in graph.to_flowmesh_nodes() if node["name"] == patient.node_id
    )
    assert flowmesh_node["spec"]["skipWhenAllInputsEmpty"] is True


def test_an_exported_router_branch_falls_back_to_per_branch_nodes() -> None:
    graph = _role_graph("[{name: out, ref: Merge}, {name: t, ref: Route.test}]")
    route_nodes = [node_id for node_id in graph.nodes if "_Route_" in node_id]
    assert len(route_nodes) == 2
    test_node = next(node_id for node_id in route_nodes if "test" in node_id)
    assert graph.output_node_map[test_node] == "t"


def _placeholder_graph(raw_branch_id: str) -> RuntimeGraph:
    patient = _role_op("Patient", "patient", "p")
    plain = """  - id: Plain
    op: LLMChatOp
    inputs: [Other.keep]
    messages: [{role: user, content: "k"}]
    config: {model: test/model}
    rowwise_template: "{{text}}"
    rowwise_columns:
      - {label: text, node: Other.keep, path: items.output.text}
"""
    workflow_yaml = f"""\
name: w
inputs:
  Rows: ['{{"text": "hello"}}']
ops:
  - id: Route
    op: RouterOp
    inputs: [Rows]
    path: text
    default_branch: patient
    rules:
      - {{branch: test, match: contains, value: "REQUEST TEST"}}
  - id: Other
    op: RouterOp
    inputs: [Rows]
    path: text
    default_branch: keep
    rules:
      - {{branch: drop, match: equals, value: "never"}}
{patient}  - id: Raw
    op: LLMChatOp
    inputs: [Route.patient]
    messages: [{{role: user, content: "hi"}}]
    config: {{model: test/model}}
    rowwise_template: '{{{{v}}}} ${{{raw_branch_id}.value.items.0.output}}'
    rowwise_columns:
      - {{label: v, node: Route.patient, path: items.output}}
{plain}outputs: [{{name: out, ref: Raw}}, {{name: plain, ref: Plain}}]
"""
    return RuntimeGraphBuilder().build(compile_yaml(workflow_yaml), node_prefix="req")


def test_a_raw_branch_placeholder_keeps_per_branch_nodes_and_is_prefixed() -> None:
    branch_id = make_id("w", "lambda", "Route.patient")
    graph = _placeholder_graph(branch_id)
    prefixed = f"{make_node_prefix('req')}__{branch_id}"
    assert prefixed in graph.nodes
    assert (
        f"{make_node_prefix('req')}__{make_id('w', 'lambda', 'Route.test')}"
        not in graph.nodes
    )
    raw = _node_of(graph, "Raw")
    assert raw.dependencies == (prefixed,)
    assert isinstance(raw.data_spec, DataFrame)
    assert raw.data_spec.messages is not None
    assert raw.data_spec.messages[0].content == (
        f"{{{{v}}}} ${{{prefixed}.value.items.0.output}}"
    )
    assert raw.data_spec.columns[0].node == prefixed
    plain = _node_of(graph, "Plain")
    (partition_id,) = [node_id for node_id in graph.nodes if "_Other_" in node_id]
    assert plain.dependencies == (partition_id,)
    assert isinstance(plain.data_spec, DataFrame)
    assert plain.data_spec.columns[0].node == partition_id
    assert plain.data_spec.columns[0].path == "value.branches.keep.text"


def _routed_workflow(output_ref: str) -> str:
    return f"""\
name: w
inputs:
  Rows: ['{{"text": "hello"}}', '{{"text": "REQUEST TEST"}}']
ops:
  - id: Norm
    op: LambdaOp
    mode: list
    inputs: [Rows]
    fn_name: norm
    code: "def norm(c):\\n    return [json.loads(v) for v in c[0]]"
  - id: Route
    op: RouterOp
    inputs: [Norm]
    path: text
    default_branch: patient
    rules:
      - {{branch: diagnose, match: equals, value: "DIAGNOSIS READY"}}
      - {{branch: test, match: contains, value: "REQUEST TEST"}}
  - id: Turn
    op: LambdaOp
    mode: list
    inputs: [Route.test]
    fn_name: turn
    code: "def turn(c):\\n    return c[0]"
outputs: [{{name: out, ref: {output_ref}}}]
"""


def test_a_branch_no_op_reads_and_no_output_names_is_not_emitted() -> None:
    workflow = {
        "name": "w",
        "inputs": {"Rows": ['{"text": "hello"}']},
        "ops": [
            {
                "id": "Norm",
                "op": "LambdaOp",
                "mode": "list",
                "inputs": ["Rows"],
                "fn_name": "norm",
                "code": "def norm(c):\n    return c[0]\n",
            },
            _router(inputs=["Norm"]),
            {
                "id": "Turn",
                "op": "LambdaOp",
                "mode": "list",
                "inputs": ["route.test"],
                "fn_name": "turn",
                "code": "def turn(c):\n    return c[0]\n",
            },
        ],
        "outputs": [{"name": "out", "ref": "Turn"}],
    }
    graph = parse_yaml_payload(workflow)["w"].ops
    branch_ids = sorted(node.id for node in graph.values() if "_route_" in node.id)
    assert len(branch_ids) == 1 and "route_test" in branch_ids[0]
    runtime = RuntimeGraphBuilder().build(compile_yaml(workflow))
    route_nodes = [node_id for node_id in runtime.nodes if "_route_" in node_id]
    assert route_nodes == [make_id("w", "lambda", "route")]


def test_a_branch_an_output_names_is_kept() -> None:
    runtime = RuntimeGraphBuilder().build(
        compile_yaml(_routed_workflow("Route.patient"))
    )
    kept = sorted(node_id for node_id in runtime.nodes if "_Route_" in node_id)
    assert kept == [
        make_id("w", "lambda", "Route.patient"),
        make_id("w", "lambda", "Route.test"),
    ]


def test_a_router_whose_branches_no_one_reads_emits_no_branch_task() -> None:
    workflow = {
        "name": "w",
        "inputs": {"Rows": ['{"text": "hello"}']},
        "ops": [
            {
                "id": "Norm",
                "op": "LambdaOp",
                "mode": "list",
                "inputs": ["Rows"],
                "fn_name": "norm",
                "code": "def norm(c):\n    return c[0]\n",
            },
            _router(inputs=["Norm"]),
            {
                "id": "Unused",
                "op": "LambdaOp",
                "mode": "list",
                "inputs": ["Norm"],
                "fn_name": "unused",
                "code": "def unused(c):\n    return c[0]\n",
            },
        ],
        "outputs": [{"name": "out", "ref": "Unused"}],
    }
    graph = parse_yaml_payload(workflow)["w"].ops
    assert not [node for node in graph.values() if "_route_" in node.id]
    runtime = RuntimeGraphBuilder().build(compile_yaml(workflow))
    assert not [node_id for node_id in runtime.nodes if "_Route_" in node_id]


def test_a_branch_read_by_a_rowwise_chat_column_is_kept() -> None:
    workflow = """\
name: w
inputs:
  Rows: ['{"case_id": "a", "text": "hello"}']
ops:
  - id: Route
    op: RouterOp
    inputs: [Rows]
    path: text
    default_branch: patient
    rules:
      - {branch: test, match: contains, value: "REQUEST TEST"}
  - id: Chat
    op: LLMChatOp
    inputs: [Route.patient]
    messages: [{role: user, content: "hi"}]
    config: {model: test/model}
    rowwise_template: "{{text}}"
    rowwise_columns:
      - {label: text, node: Route.patient, path: items.output}
outputs: [{name: out, ref: Chat}]
"""
    runtime = RuntimeGraphBuilder().build(compile_yaml(workflow))
    kept = [node_id for node_id in runtime.nodes if "_Route_" in node_id]
    assert kept == [make_id("w", "lambda", "Route")]


def test_a_planner_round_keeps_every_branch() -> None:
    plan = {
        "next": "subgraph",
        "ops": [
            {"id": "src", "op": "DataOp", "data": ["x"]},
            {
                "id": "route",
                "op": "RouterOp",
                "inputs": ["src"],
                "path": "kind",
                "default_branch": "ok",
                "rules": [
                    {"branch": "no", "match": "equals", "value": "no"},
                    {"branch": "skip", "match": "equals", "value": "skip"},
                ],
            },
            {
                "id": "tail",
                "op": "LambdaOp",
                "inputs": ["route.ok"],
                "fn_name": "tail",
                "code": "def tail(c):\n    return c[0]\n",
            },
        ],
        "export": ["route.no"],
    }
    from lumilake_server.routes.jobs import _admit_subgraph

    admitted = driver.validate_plan_text(json.dumps(plan))
    assert admitted is not None
    subgraph = _admit_subgraph(admitted, {}, 8, None, {})
    assert sorted(op.id for op in subgraph if op.id.startswith("route.")) == [
        "route.no",
        "route.ok",
        "route.skip",
    ]
    round_build = driver.build_round(
        subgraph,
        node_registry={},
        round_index=1,
        goal="g",
        observations=[],
        topology=[],
        preview_width=100,
        model="m",
        max_tokens=10,
        temperature=0.1,
        include_proposer=False,
        export=["route.no"],
    )
    assert "route.skip" in round_build.leaf_user_ids
    assert "route.skip" not in round_build.export_user_ids


def test_a_router_with_one_read_branch_drops_the_others_from_its_partition() -> None:
    router = _document(_router())
    branch = next(
        item
        for item in expand_routers([router], referenced={"route.test"})
        if isinstance(item, LambdaDoc)
    )
    assert branch.id == "route.test" and branch.partition is not None
    namespace: dict[str, Any] = {}
    exec(branch.partition.code, namespace)
    result = namespace["route_partition"]([list(_ROWS)])["branches"]
    assert sorted(result) == ["test"]
    assert [row["case_id"] for row in result["test"]] == ["c", "d"]


def _template_with_router(second_reads: str | None) -> DriverTemplate:
    first = [
        _state("S_r{{round}}", ["Symbols"]),
        {
            "id": "route_r{{round}}",
            "op": "RouterOp",
            "inputs": ["S_r{{round}}"],
            "path": "kind",
            "default_branch": "ok",
            "rules": [{"branch": "skip", "match": "equals", "value": "skip"}],
        },
        _state("Live_r{{round}}", ["route_r{{round}}.ok"]),
    ]
    next_ops = [
        _state("S_r{{round}}", ["Live_r{{prev}}"]),
        {
            "id": "route_r{{round}}",
            "op": "RouterOp",
            "inputs": ["S_r{{round}}"],
            "path": "kind",
            "default_branch": "ok",
            "rules": [{"branch": "skip", "match": "equals", "value": "skip"}],
        },
        _state("Live_r{{round}}", ["route_r{{round}}.ok"]),
    ]
    if second_reads is not None:
        next_ops.append(_state("Late_r{{round}}", [second_reads]))
    return DriverTemplate.model_validate(
        {
            "first": {"ops": first, "export": ["Live_r{{round}}"]},
            "next": {"ops": next_ops, "export": ["Live_r{{round}}"]},
            "stop_when_empty": "Live_r{{prev}}",
        }
    )


def test_a_template_drops_a_branch_no_round_reads() -> None:
    template = _template_with_router(None)
    validate_template(template, None, max_nodes_per_round=16, max_rounds=4)
    referenced = template_referenced(template, None, 4)
    assert "route_r0.skip" not in referenced and "route_r3.skip" not in referenced
    plan = plan_for_round(template, 1)
    expanded = expand_routers(resolve_subgraph(plan.ops, None), referenced=referenced)
    assert sorted(op.id for op in expanded if op.id.startswith("route_r0.")) == [
        "route_r0.ok",
    ]


def test_a_template_keeps_a_branch_a_later_round_reads() -> None:
    # The next body reads the previous round's unread branch. All rendered
    # rounds are known at submit, so round 1 keeps route_r0.skip and round 2
    # binds it.
    template = _template_with_router("route_r{{prev}}.skip")
    validate_template(template, None, max_nodes_per_round=16, max_rounds=4)
    referenced = template_referenced(template, None, 4)
    assert {"route_r0.skip", "route_r1.skip", "route_r2.skip"} <= referenced
    plan = plan_for_round(template, 1)
    expanded = expand_routers(resolve_subgraph(plan.ops, None), referenced=referenced)
    assert sorted(op.id for op in expanded if op.id.startswith("route_r0.")) == [
        "route_r0.ok",
        "route_r0.skip",
    ]
