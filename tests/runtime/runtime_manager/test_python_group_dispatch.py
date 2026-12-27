"""Fused python steps through dispatch: the generated tasks run and agree."""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from lumilake_server.data_specs import PYTHON_TASK_TYPE
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime import python_step
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.support.workflows import build_runtime_graph, compile_spec

_STEP = "{{id: {id}, op: LambdaOp, mode: row, inputs: [{inputs}], fn_name: f,\n"


def _row(step: str, inputs: str, body: str) -> str:
    """A row step returning ``body``, over one input ``a`` or several ``a, b, c``."""
    names = "abc"[: len(inputs.split(","))]
    unpack = f"{', '.join(names)} = v" if len(names) > 1 else "a = ''.join(v)"
    return (
        f"  - {_STEP.format(id=step, inputs=inputs)}"
        f'     code: "def f(v):\\n    {unpack}\\n    return {body}"}}\n'
    )


def _fetch(step: str, source: str) -> str:
    return (
        f"  - {{id: {step}, op: DataRetrievalOp, inputs: [{source}],\n"
        "     data_spec: {type: lumid, mode: sql, output_format: jsonl, rows: one,\n"
        '       verify: false, template: "{sql}",\n'
        f"       params: [{{label: sql, node: {source}, path: items.output}}],\n"
        "       param_bindings: [{label: sql, input: 0}]}}\n"
    )


def _chat2(step: str, first: str, second: str) -> str:
    return (
        f"  - {{id: {step}, op: LLMChatOp, inputs: [{first}, {second}],\n"
        '     messages: [{role: user, content: "Answer."}],\n'
        "     config: {model: test/model},\n"
        '     rowwise_template: "Compare {one} and {two}",\n'
        f"     rowwise_columns: [{{label: one, node: {first}, path: items.output}},\n"
        f"       {{label: two, node: {second}, path: items.output}}]}}\n"
    )


def _chat(step: str, source: str) -> str:
    return (
        f"  - {{id: {step}, op: LLMChatOp, inputs: [{source}],\n"
        '     messages: [{role: user, content: "Answer."}],\n'
        "     config: {model: test/model},\n"
        '     rowwise_template: "Reply to {text}",\n'
        f"     rowwise_columns: [{{label: text, node: {source},"
        " path: items.output}]}\n"
    )


# A turn of an agent loop: state and prompt, a model call, a retrieval for one
# branch of the reply, a fork that rejoins, and two results from the merged rows.
_ROUND = (
    """
name: g
inputs:
  Rows: ['one', 'two']
ops:
"""
    + _row("State", "Rows", "a + '-state'")
    + _row("Prompt", "State", "a + '-prompt'")
    + _chat("Turn", "Prompt")
    + _row("Parsed", "Turn", "a + '-parsed'")
    + _row("Query", "Parsed", "a + '-query'")
    + _fetch("Fetch", "Query")
    + _row("Found", "Fetch", "a + '-found'")
    + _row("Get", "Parsed", "a + '-get'")
    + _row("Post", "Parsed", "a + '-post'")
    + _row("Merged", "Get, Post, Found", "a + b + c")
    + _row("Live", "Merged", "a + '-live'")
    + _row("Tally", "Merged", "a + '-tally'")
    + """outputs:
  - {name: live, ref: Live}
  - {name: tally, ref: Tally}
"""
)

# A source that reaches one model call directly and another through a later
# step, a model call reading two steps that a later step reads too, and a
# pipeline no model reads.
_SKEWED = (
    """
name: g
inputs:
  Rows: ['one', 'two']
  Other: ['x', 'y']
ops:
"""
    + _row("Clean", "Rows", "a + '-clean'")
    + _row("Meta", "Rows", "a + '-meta'")
    + _chat("Ask", "Clean")
    + _row("Report", "Ask, Meta", "a + b")
    + _row("Note", "Report", "a + '-note'")
    + _chat("Again", "Report")
    + _row("First", "Other", "a + '-1'")
    + _row("Second", "First", "a + '-2'")
    + _row("Third", "First, Second", "a + b")
    + _row("Left", "Other", "a + '-left'")
    + _row("Right", "Left", "a + '-right'")
    + _chat2("Judge", "Left", "Right")
    + _row("Sum", "Left, Right, Judge", "a + b + c")
    + """outputs:
  - {name: sum, ref: Sum}
  - {name: again, ref: Again}
  - {name: note, ref: Note}
  - {name: third, ref: Third}
  - {name: second, ref: Second}
"""
)


# A router round: a list step feeds a router whose branches a list step, a row
# step and a merge read; the partition and both branch readers share one task.
_ROUTER_ROUND = """
name: g
inputs:
  Rows: ['{"task_id":"a","route":"get_ok","sql":"S1"}',
         '{"task_id":"b","route":"get_err"}',
         '{"task_id":"c","route":"post","text":"POST x"}']
ops:
  - id: Parse
    op: LambdaOp
    mode: list
    inputs: [Rows]
    fn_name: parse
    code: |
      def parse(c):
          return c[0]
  - id: Route
    op: RouterOp
    inputs: [Parse]
    path: route
    default_branch: invalid
    rules:
      - {branch: get_ok, match: equals, value: get_ok}
      - {branch: get_err, match: equals, value: get_err}
      - {branch: post, match: equals, value: post}
  - id: GetSql
    op: LambdaOp
    mode: list
    fn_name: get_sql
    inputs: [Route.get_ok]
    code: |
      def get_sql(items):
          rows = items[0] if items else []
          return [{"task_id": r["task_id"], "sql": r["sql"]} for r in rows]
  - id: PostRow
    op: LambdaOp
    mode: row
    fn_name: post_row
    inputs: [Route.post]
    code: |
      def post_row(row):
          t = row[0]
          return {"task_id": t["task_id"], "post": t["text"]}
  - id: Merge
    op: LambdaOp
    mode: list
    fn_name: merge
    inputs: [GetSql, PostRow, Route.get_err]
    code: |
      def merge(items):
          out = []
          for column in items:
              out.extend(column)
          return sorted(out, key=lambda r: r["task_id"])
outputs:
  - {name: out, ref: Merge}
"""


def _graph(document: str) -> RuntimeGraph:
    return build_runtime_graph(compile_spec(parse_yaml_payload(document)["g"]))


def _user_id(node_id: str) -> str:
    """The workflow's own id inside a runtime node id."""
    match = re.match(r"^[a-z]+_g_(.+)_\d+$", node_id)
    return match.group(1) if match else node_id


def _dig(value: Any, parts: list[str]) -> Any:
    """Follow a reference path the way FlowMesh does, mapping over lists."""
    for part in parts:
        if isinstance(value, list):
            value = (
                value[int(part)] if part.isdigit() else [item[part] for item in value]
            )
        else:
            value = value[part]
    return value


def _references(spec: Any) -> list[tuple[str, str]]:
    if isinstance(spec, dict):
        own = (
            [(spec["node"], spec["path"])]
            if isinstance(spec.get("node"), str) and "path" in spec
            else []
        )
        return own + [ref for item in spec.values() for ref in _references(item)]
    if isinstance(spec, list):
        return [ref for item in spec for ref in _references(item)]
    if isinstance(spec, str):
        return re.findall(r"\$\{([^}.]+)\.([^}]+)\}", spec)
    return []


async def _dispatch(
    manager: FlowmeshRuntimeManager, graph: RuntimeGraph, fuse: bool
) -> tuple[list[dict[str, Any]], RequestInfo]:
    python = [n for n, op in graph.nodes.items() if op.task_type == PYTHON_TASK_TYPE]
    others = [n for n in graph.nodes if n not in python]
    request = RequestInfo("req", {}, {}, gpu_worker_ids={"gpu"})
    request.fuse_python_steps = fuse
    spec, _, _ = await manager._build_task_spec(
        request_info=request,
        runtime_graph=graph,
        schedule=Schedule(worker_assignment={"cpu": python, "gpu": others}),
    )
    return spec["spec"]["graph"]["nodes"], request


def _execute(
    tasks: list[dict[str, Any]], runtime: Path, work: Path
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Run every task in dependency order; a model echoes what it was given.

    Returns each task's result and each model task's resolved inputs.
    """
    results: dict[str, Any] = {}
    given: dict[str, list[Any]] = {}
    pending = {task["name"]: task for task in tasks}
    while pending:
        ready = [
            name
            for name, task in pending.items()
            if all(dep in results for dep in task.get("dependsOn", []))
        ]
        assert ready, f"tasks wait on each other: {sorted(pending)}"
        for name in ready:
            task = pending.pop(name)
            spec = task["spec"]
            if spec["taskType"] != PYTHON_TASK_TYPE:
                reads = [
                    _dig(results[node], path.split("."))
                    for node, path in _references(spec)
                ]
                assert reads and {node for node, _ in _references(spec)} <= set(
                    task["dependsOn"]
                )
                given[name] = reads
                results[name] = {"items": [{"output": f"said {v}"} for v in reads[0]]}
                continue
            stages = {}
            for entry in spec.get("inputs", []):
                assert entry["stage"] in task["dependsOn"]
                stage = work / name / entry["stage"]
                stage.mkdir(parents=True)
                (stage / "results.json").write_text(
                    json.dumps({"task_id": "t", "result": results[entry["stage"]]})
                )
                stages[entry["stage"]] = str(stage)
            code = spec["code"].replace(python_step.TASK_RUNTIME_MOUNT, str(runtime))
            namespace: dict[str, Any] = {}
            exec(code, namespace)
            results[name] = {"value": namespace["main"](stages)}
    return results, given


def _value_of(
    node_id: str,
    results: Mapping[str, Any],
    reads: Mapping[str, tuple[str, str]],
) -> Any:
    if node_id in reads:
        task, key = reads[node_id]
        return results[task]["value"]["members"][key]
    return results[node_id]["value"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "document,groups,returned",
    [
        pytest.param(
            _ROUND,
            [
                ["State", "Prompt"],
                ["Parsed", "Query"],
                ["Found", "Get", "Post", "Merged", "Live", "Tally"],
            ],
            ["Parsed", "Query", "Live", "Tally"],
            id="agent-round",
        ),
        pytest.param(
            _SKEWED,
            [["First", "Second", "Third"], ["Meta", "Report"], ["Left", "Right"]],
            ["Second", "Third", "Left", "Right"],
            id="skewed-reads",
        ),
        pytest.param(
            _ROUTER_ROUND,
            [["Parse", "Route", "GetSql", "PostRow", "Merge"]],
            [],
            id="router-round",
        ),
    ],
)
async def test_fused_steps_return_what_separate_steps_return(
    flowmesh_manager: FlowmeshRuntimeManager,
    job_storage: Any,
    lumid_envs: Any,
    task_runtime_path: Path,
    tmp_path: Path,
    document: str,
    groups: list[list[str]],
    returned: list[str],
) -> None:
    graph = _graph(document)
    plain_tasks, plain = await _dispatch(flowmesh_manager, graph, fuse=False)
    fused_tasks, fused = await _dispatch(flowmesh_manager, graph, fuse=True)

    assert sorted(
        sorted(_user_id(n) for n in run) for run in fused.python_chains.values()
    ) == sorted(sorted(group) for group in groups)
    assert len(plain_tasks) - len(fused_tasks) == sum(len(g) - 1 for g in groups)

    plain_results, plain_given = _execute(
        plain_tasks, task_runtime_path, tmp_path / "plain"
    )
    fused_results, fused_given = _execute(
        fused_tasks, task_runtime_path, tmp_path / "fused"
    )
    assert plain.python_member_reads == {}
    assert {_user_id(n) for n in fused.python_member_reads} == set(returned)
    assert fused_given == plain_given
    for node_id in graph.output_node_map:
        if graph.nodes[node_id].task_type == PYTHON_TASK_TYPE:
            assert _value_of(
                node_id, fused_results, fused.python_member_reads
            ) == _value_of(node_id, plain_results, {})

    # No task sits on both sides of a model call's inputs, so a model waits for
    # no step it does not need.
    for model, op in graph.nodes.items():
        if op.task_type == PYTHON_TASK_TYPE:
            continue
        needed: set[str] = set()
        stack = list(op.dependencies)
        while stack:
            node_id = stack.pop()
            if node_id in graph.nodes and node_id not in needed:
                needed.add(node_id)
                stack.extend(graph.nodes[node_id].dependencies)
        for run in fused.python_chains.values():
            assert set(run) <= needed or not set(run) & needed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "document",
    [_ROUND, _SKEWED, _ROUTER_ROUND],
    ids=["agent-round", "skewed-reads", "router-round"],
)
async def test_no_task_is_sent_over_the_code_limit(
    flowmesh_manager: FlowmeshRuntimeManager,
    job_storage: Any,
    lumid_envs: Any,
    task_runtime_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    document: str,
) -> None:
    graph = _graph(document)

    def sizes(tasks: list[dict[str, Any]]) -> list[int]:
        return [
            len(task["spec"]["code"].encode())
            for task in tasks
            if task["spec"]["taskType"] == PYTHON_TASK_TYPE
        ]

    plain_tasks, _ = await _dispatch(flowmesh_manager, graph, fuse=False)
    uncapped, _ = await _dispatch(flowmesh_manager, graph, fuse=True)
    limit = max(sizes(uncapped)) - 1
    monkeypatch.setattr(python_step, "MAX_CHAIN_CODE_BYTES", limit)

    tasks, request = await _dispatch(flowmesh_manager, graph, fuse=True)

    assert max(sizes(tasks)) <= limit
    results, given = _execute(tasks, task_runtime_path, tmp_path / "capped")
    plain_results, plain_given = _execute(
        plain_tasks, task_runtime_path, tmp_path / "plain"
    )
    assert given == plain_given
    for node_id in graph.output_node_map:
        if graph.nodes[node_id].task_type == PYTHON_TASK_TYPE:
            assert _value_of(
                node_id, results, request.python_member_reads
            ) == _value_of(node_id, plain_results, {})
