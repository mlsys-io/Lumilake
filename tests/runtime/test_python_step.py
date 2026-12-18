"""A LambdaOp that no LLM consumes compiles to its own FlowMesh python task."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from flowmesh.models.result import PythonResult, ResultEnvelope

from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import (
    ColumnPlanEntry,
    GpuRequest,
    Message,
    PlanKind,
    PythonData,
    build_column_table,
)
from lumilake_server.graphs import Graph
from lumilake_server.ops import (
    FormatOp,
    FormatSpec,
    LambdaOp,
    LambdaSpec,
    OpMessage,
    PythonMode,
    as_output,
    input_placeholder,
    lambda_op,
    llm_chat,
    serialize_fn,
)
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.paths import DotPath
from lumilake_server.runtime import lambda_task_helpers, python_step
from lumilake_server.runtime.lambda_task_helpers import ExpandOnEmpty, ReduceOnFail
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.runtime.runtime_ops import RuntimeOp
from lumilake_server.utils import lambda_runtime
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.support.retrieval import retrieval_op
from tests.support.runtime_graphs import walk
from tests.support.workflows import build_runtime_graph_from_yaml

pytestmark = pytest.mark.usefixtures("lumid_envs")

_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def _shout(inputs: list[Any]) -> str:
    return str(inputs[0]).upper()


@pytest.fixture(autouse=True)
def _job_storage(monkeypatch: pytest.MonkeyPatch) -> InMemoryJobStorage:
    """Point blob publishing at an in-memory store and return that store."""
    storage = InMemoryJobStorage()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: storage,
    )
    return storage


def _python_nodes(graph: Any) -> dict[str, Any]:
    return {k: n for k, n in graph.nodes.items() if n.task_type == "python"}


def _entries(plan: list[dict[str, Any]]) -> python_step.ColumnPlan:
    return [ColumnPlanEntry.model_validate(entry) for entry in plan]


def _published_blobs(
    plan: python_step.ColumnPlan,
) -> dict[str, python_step.PublishedBlob]:
    blobs = [python_step.runtime_blob(), *python_step.literal_blobs(plan).values()]
    return {blob.key: blob for blob in blobs}


def _spec(node: Any) -> dict[str, Any]:
    return python_step.flowmesh_spec(
        node.node_id, node.data_spec, _published_blobs(node.data_spec.plan)
    )


def test_lambda_over_input_is_a_standalone_python_task() -> None:
    stock = input_placeholder("Stock")
    lower = lambda_op([stock], lambda inputs: str(inputs[0]).lower())
    compiled = Graph.from_ops([as_output("lowered", lower)]).compile(
        Stock=["NVDA", "AAPL"]
    )
    graph = RuntimeGraphBuilder().build(compiled)

    (node,) = _python_nodes(graph).values()
    assert node.dependencies == ()
    assert graph.output_node_map == {node.node_id: "lowered"}
    fm = node.to_flowmesh_node()["spec"]
    assert fm["taskType"] == "python"
    assert fm["data"]["plan"]


def test_lambda_over_llm_reads_the_llm_stage() -> None:
    stock = input_placeholder("Stock")
    llm = llm_chat(
        [OpMessage(role="user", content=stock)],
        config=GenerationConfig(model=_MODEL),
    )
    shout = lambda_op([llm], lambda inputs: str(inputs[0]).upper())
    compiled = Graph.from_ops([as_output("shouted", shout)]).compile(Stock=["NVDA"])
    graph = RuntimeGraphBuilder().build(compiled)

    node = _python_nodes(graph)[shout.id]
    assert node.dependencies == (llm.id,)
    assert graph.topological_order().index(llm.id) < graph.topological_order().index(
        shout.id
    )


def test_standalone_lambda_over_rowwise_llm_flattens_plan_entry() -> None:
    """A standalone (row-mode) Lambda reading a rowwise LLM must mark the plan
    entry ``flatten`` so the python step expands the grouped item back to one
    value per row."""
    stock = input_placeholder("Stock")
    shout = lambda_op([stock], lambda inputs: str(inputs[0]).upper())
    reply = llm_chat(
        [OpMessage(role="user", content="Reply {r}")],
        config=GenerationConfig(model=_MODEL),
        rowwise_template="Reply {r}",
        rowwise_columns=build_column_table(
            [{"label": "r", "node": shout.id, "path": "items.output"}],
            "rowwise_columns",
        ),
    )
    reply.inputs.append(shout)
    tally = lambda_op([reply], lambda inputs: str(len(inputs[0])))
    compiled = Graph.from_ops([as_output("n", tally)]).compile(
        Stock=["NVDA", "AAPL", "MSFT"]
    )
    graph = RuntimeGraphBuilder().build(compiled)

    node = _python_nodes(graph)[tally.id]
    (reply_plan,) = node.data_spec.model_dump(exclude_none=True)["plan"]
    assert reply_plan == {"kind": "stage", "node": reply.id, "flatten": True}


def test_lambda_built_by_recursion_keeps_its_own_mapping() -> None:
    """An upstream Lambda inlined into an LLM is skipped at its own turn, so a
    later Lambda reading it builds it by recursion; each step keeps its own
    runtime id, as it does when it lowers on its own."""
    stock = input_placeholder("Stock")
    inlined = lambda_op([stock], lambda inputs: str(inputs[0]).lower())
    llm = llm_chat(
        [OpMessage(role="user", content=inlined)],
        config=GenerationConfig(model="meta-llama/Llama-3.1-8B-Instruct"),
    )
    reader = lambda_op([inlined, llm], lambda inputs: str(inputs[0]))
    compiled = Graph.from_ops([as_output("out", reader)]).compile(Stock=["NVDA"])

    graph = RuntimeGraphBuilder().build(compiled)

    assert graph.dsl_to_runtime[inlined.id] == [inlined.id]
    assert graph.dsl_to_runtime[reader.id] == [reader.id]
    assert graph.dsl_to_runtime[llm.id] == [llm.id]
    # A step built by recursion is recorded before the op that built it.
    assert list(graph.dsl_to_runtime).index(inlined.id) < list(
        graph.dsl_to_runtime
    ).index(reader.id)


def test_lambda_chain_compiles_both_steps() -> None:
    stock = input_placeholder("Stock")
    first = lambda_op([stock], lambda inputs: str(inputs[0]).lower())
    second = lambda_op([first], lambda inputs: str(inputs[0]) + "!")
    compiled = Graph.from_ops([as_output("out", second)]).compile(Stock=["NVDA"])
    graph = RuntimeGraphBuilder().build(compiled)

    nodes = _python_nodes(graph)
    assert set(nodes) == {first.id, second.id}
    assert nodes[second.id].dependencies == (first.id,)
    assert graph.dsl_to_runtime == {first.id: [first.id], second.id: [second.id]}


def test_lambda_read_by_llm_stays_inlined() -> None:
    stock = input_placeholder("Stock")
    greeting = FormatOp(FormatSpec(template="Hello, {name}!"), name=stock)
    shout = lambda_op([greeting], lambda inputs: str(inputs[0]).upper())
    llm = llm_chat(
        [OpMessage(role="user", content=shout)],
        config=GenerationConfig(model=_MODEL),
    )
    compiled = Graph.from_ops([as_output("result", llm)]).compile(Stock=["NVDA"])
    graph = RuntimeGraphBuilder().build(compiled)
    assert _python_nodes(graph) == {}


def test_lambda_fed_to_llm_and_retrieval_runs_as_python_step() -> None:
    """A row-mode LambdaOp feeding both an LLM and a DataRetrievalOp must
    materialize as a python step so the retrieval node can reference it."""
    stock = input_placeholder("Stock")
    terms = lambda_op([stock], lambda inputs: str(inputs[0]).upper())
    retrieval = retrieval_op(
        data_spec={
            "type": "lumid",
            "mode": "sql",
            "template": "SELECT * FROM t WHERE q = :q",
            "params": [{"label": "q", "node": terms.id, "path": "items.output"}],
        },
        inputs=[terms],
    )
    llm = llm_chat(
        [
            OpMessage(role="user", content=terms),
            OpMessage(role="user", content=retrieval),
        ],
        config=GenerationConfig(model=_MODEL),
    )
    compiled = Graph.from_ops([as_output("result", llm)]).compile(Stock=["NVDA"])
    graph = RuntimeGraphBuilder().build(compiled)

    assert terms.id in _python_nodes(graph)
    assert graph.nodes[retrieval.id].dependencies == (terms.id,)


def test_lambda_named_only_by_retrieval_dependency_materializes() -> None:
    """A row-mode LambdaOp that is a DataRetrievalOp input (so it lands in the
    retrieval node's dependencies) but is not referenced by any data_spec must
    still materialize as a python step, so no FlowMesh dependsOn points at an
    unemitted node."""
    stock = input_placeholder("Stock")
    terms = lambda_op([stock], lambda inputs: str(inputs[0]).upper())
    retrieval = retrieval_op(
        data_spec={
            "type": "lumid",
            "mode": "sql",
            "template": "SELECT 1",
        },
        inputs=[terms],
    )
    llm = llm_chat(
        [
            OpMessage(role="user", content=terms),
            OpMessage(role="user", content=retrieval),
        ],
        config=GenerationConfig(model=_MODEL),
    )
    compiled = Graph.from_ops([as_output("result", llm)]).compile(Stock=["NVDA"])
    graph = RuntimeGraphBuilder().build(compiled)

    assert terms.id in _python_nodes(graph)
    assert graph.nodes[retrieval.id].dependencies == (terms.id,)


def test_documented_yaml_example_builds() -> None:
    """docs/OPS.md's LambdaOp example: a LambdaOp as the workflow output."""
    payload = """
name: lambda-output
inputs:
  Stock: ["NVDA"]
ops:
  - id: "Lowercase"
    op: LambdaOp
    inputs: [Stock]
    fn_name: lowercase
    code: |
      def lowercase(inputs: tuple[str, ...]) -> str:
          (symbol,) = inputs
          return symbol.lower()
outputs:
  - name: lowercased
    ref: "Lowercase"
"""
    graph = build_runtime_graph_from_yaml(payload)
    assert len(_python_nodes(graph)) == 1


def test_row_mode_rejects_unequal_multi_row_inputs() -> None:
    a = input_placeholder("A")
    b = input_placeholder("B")
    combine = lambda_op([a, b], lambda inputs: str(inputs[0]) + str(inputs[1]))
    compiled = Graph.from_ops([as_output("out", combine)]).compile(
        A=["a1", "a2"], B=["b1", "b2", "b3"]
    )
    with pytest.raises(ValueError, match="different row counts"):
        RuntimeGraphBuilder().build(compiled)


def test_row_mode_accepts_one_and_multi_row_inputs() -> None:
    a = input_placeholder("A")
    b = input_placeholder("B")
    combine = lambda_op([a, b], lambda inputs: str(inputs[0]) + str(inputs[1]))
    compiled = Graph.from_ops([as_output("out", combine)]).compile(
        A=["a1", "a2", "a3"], B=["b"]
    )
    graph = RuntimeGraphBuilder().build(compiled)
    assert len(_python_nodes(graph)) == 1


def test_aligned_mode_rejects_unequal_multi_row_inputs() -> None:
    a = input_placeholder("A")
    b = input_placeholder("B")
    combine = lambda_op(
        [a, b],
        lambda inputs: [
            str(inputs[0][i]) + str(inputs[1][i]) for i in range(len(inputs[0]))
        ],
        mode=PythonMode.ALIGNED,
    )
    compiled = Graph.from_ops([as_output("out", combine)]).compile(
        A=["a1", "a2"], B=["b1", "b2", "b3"]
    )
    with pytest.raises(ValueError, match="different row counts"):
        RuntimeGraphBuilder().build(compiled)


def test_list_mode_accepts_unequal_multi_row_inputs() -> None:
    a = input_placeholder("A")
    b = input_placeholder("B")
    combine = lambda_op(
        [a, b],
        lambda inputs: [
            str(inputs[0][i]) + str(inputs[1][i]) for i in range(len(inputs[0]))
        ],
        mode=PythonMode.LIST,
    )
    compiled = Graph.from_ops([as_output("out", combine)]).compile(
        A=["a1", "a2"], B=["b1", "b2", "b3"]
    )
    graph = RuntimeGraphBuilder().build(compiled)
    assert len(_python_nodes(graph)) == 1


@pytest.mark.parametrize("mode", [PythonMode.EXPAND, PythonMode.REDUCE])
def test_expand_and_reduce_build_standalone_steps_with_their_mode(
    mode: PythonMode,
) -> None:
    """An expand or reduce LambdaOp compiles to its own python task with its mode."""
    stock = input_placeholder("Stock")
    source = lambda_op([stock], lambda row: [row[0], row[0]])
    llm = llm_chat(
        [OpMessage(role="user", content="Reply {r}")],
        config=GenerationConfig(model=_MODEL),
        rowwise_template="Say {v}",
        rowwise_columns=build_column_table(
            [{"label": "v", "node": source.id, "path": "items.output"}],
            "rowwise_columns",
        ),
    )
    llm.inputs.append(source)
    if mode is PythonMode.REDUCE:

        def count_rows(rows: list[Any]) -> int:
            return len(rows)

        reading = LambdaOp(
            [llm],
            count_rows,
            spec=LambdaSpec(
                fn_name="count_rows",
                code=serialize_fn(count_rows),
                mode=PythonMode.REDUCE,
                by="v",
            ),
        )
    else:
        reading = lambda_op([llm], lambda row: [row[0], row[0]], mode=PythonMode.EXPAND)
    compiled = Graph.from_ops([as_output("out", reading)]).compile(Stock=["a", "b"])
    graph = RuntimeGraphBuilder().build(compiled)

    node = _python_nodes(graph)[reading.id]
    assert node.data_spec.mode == mode
    assert node.data_spec.plan == _entries(
        [{"kind": "stage", "node": llm.id, "flatten": True}]
    )
    assert node.dependencies == (llm.id,)
    assert graph.output_paths[node.node_id] == "items.output"


def test_python_step_records_its_row_count_with_a_runtime_hint() -> None:
    a = input_placeholder("A")
    b = input_placeholder("B")

    def concat(inputs: list[Any]) -> str:
        return str(inputs[0]) + str(inputs[1])

    def total(inputs: list[Any]) -> list[int]:
        return [len(inputs[0]) + len(inputs[1])]

    row = LambdaOp(
        [a, b],
        concat,
        spec=LambdaSpec(
            fn_name="concat", code=serialize_fn(concat), expected_runtime_s=2
        ),
    )
    whole = LambdaOp(
        [a, b],
        total,
        spec=LambdaSpec(
            fn_name="total",
            code=serialize_fn(total),
            mode=PythonMode.LIST,
            expected_runtime_s=2,
        ),
    )
    plain = lambda_op([a, b], lambda inputs: str(inputs[0]) + str(inputs[1]))
    compiled = Graph.from_ops(
        [as_output("row", row), as_output("whole", whole), as_output("plain", plain)]
    ).compile(A=["a1", "a2", "a3"], B=["b"])
    graph = RuntimeGraphBuilder().build(compiled)

    assert graph.nodes[row.id].data_spec.model_dump(exclude_none=True)["row_count"] == 3
    assert (
        graph.nodes[whole.id].data_spec.model_dump(exclude_none=True)["row_count"] == 3
    )
    assert "row_count" not in graph.nodes[plain.id].data_spec.model_dump(
        exclude_none=True
    )
    assert "row_count" not in _spec(graph.nodes[row.id])


def test_python_step_omits_row_count_when_an_input_count_is_unknown() -> None:
    a = input_placeholder("A")
    inner = lambda_op([a], lambda inputs: list(inputs[0]), mode=PythonMode.LIST)

    def count(inputs: list[Any]) -> list[int]:
        return [len(inputs[0])]

    outer = LambdaOp(
        [inner, a],
        count,
        spec=LambdaSpec(
            fn_name="count",
            code=serialize_fn(count),
            mode=PythonMode.LIST,
            expected_runtime_s=2,
        ),
    )
    compiled = Graph.from_ops([as_output("out", outer)]).compile(A=["a1", "a2"])
    graph = RuntimeGraphBuilder().build(compiled)

    assert "row_count" not in graph.nodes[outer.id].data_spec.model_dump(
        exclude_none=True
    )


# ------------------------------------------------------------------ #
# The generated wrapper, executed
# ------------------------------------------------------------------ #


def _run_wrapper(
    task_runtime_path: Path,
    code: str,
    plan: list[dict[str, Any]],
    inputs: dict[str, str],
    fn_name: str | None = None,
    mode: PythonMode = PythonMode.ROW,
    by: str | None = None,
    seeded: bool = False,
):
    """Run the generated wrapper; ``fn_name`` defaults to the name the code defines."""
    declared = fn_name or lambda_runtime.validate_source(code, seeded=seeded)
    namespace: dict[str, Any] = {}
    runtime_mount = str(task_runtime_path)
    exec(
        python_step.wrapper_source(
            "op-1",
            declared,
            code,
            _entries(plan),
            ReduceOnFail.FAIL_GROUP,
            ExpandOnEmpty.DROP,
            mode,
            by,
        ).replace(python_step.TASK_RUNTIME_MOUNT, runtime_mount),
        namespace,
    )
    return namespace["main"](inputs)


def _run_reshape(
    task_runtime_path: Path,
    mode: PythonMode,
    plan: list[dict[str, Any]],
    inputs: dict[str, str],
    template: str = "{symbol}: {title}",
):
    """Run a generated flatten/regroup step, which never calls user code."""
    namespace: dict[str, Any] = {}
    runtime_mount = str(task_runtime_path)
    if mode is PythonMode.FLATTEN:
        code = python_step.flatten_source("reshape", _entries(plan), template).replace(
            python_step.TASK_RUNTIME_MOUNT, runtime_mount
        )
    else:
        code = python_step.regroup_source("reshape", _entries(plan)).replace(
            python_step.TASK_RUNTIME_MOUNT, runtime_mount
        )
    exec(code, namespace)
    return namespace["main"](inputs)


def test_runtime_blob_imports_where_lumilake_server_is_absent(tmp_path: Path) -> None:
    """The worker loads the blob with no ``lumilake_server`` package, so nothing
    the blob runs at import may reach it."""
    blob = tmp_path / "lumilake-runtime.py"
    blob.write_bytes(python_step.runtime_blob().body)
    script = (
        f"ns = {{}}\n"
        f"exec(compile(open({str(blob)!r}).read(), 'blob', 'exec'), ns)\n"
        "assert ns['decode']('{\"a\": 1}') == {'a': 1}\n"
        "assert ns['decode']('plain') == 'plain'\n"
        "assert ns['text']({'k': 1}) == '{\"k\": 1}'\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def _stage(tmp_path: Path, name: str, result: dict[str, Any]) -> str:
    stage = tmp_path / name
    stage.mkdir()
    (stage / "results.json").write_text(json.dumps({"task_id": "t", "result": result}))
    return str(stage)


def test_wrapper_reads_an_indexed_path_into_an_api_reply(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    reply = {"choices": [{"message": {"content": '{"eligibility": "yes"}'}}]}
    api_dir = _stage(tmp_path, "api", {"items": [{"index": 0, "json": reply}]})
    out = _run_wrapper(
        task_runtime_path,
        "def keep(row):\n    return row[0]\n",
        [{"kind": "stage", "node": "api", "path": "json.choices[0].message.content"}],
        {"api": api_dir},
    )
    assert out["items"][0]["output"] == '{"eligibility": "yes"}'


def test_wrapper_applies_fn_per_row_and_broadcasts(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    llm_dir = _stage(tmp_path, "llm", {"items": [{"output": "a"}, {"output": "b"}]})
    out = _run_wrapper(
        task_runtime_path,
        "def join(inputs):\n    return '-'.join(inputs)\n",
        [{"kind": "stage", "node": "llm"}, {"kind": "literal", "values": ["x"]}],
        {"llm": llm_dir},
    )
    assert out == {
        "items": [{"output": "a-x", "value": "a-x"}, {"output": "b-x", "value": "b-x"}]
    }

    mounted = tmp_path / "values.json"
    mounted.write_text(json.dumps(["mounted"]))
    assert _run_wrapper(
        task_runtime_path,
        "def identity(inputs):\n    return str(inputs[0])\n",
        [{"kind": "literal", "file": str(mounted)}],
        {},
    ) == {"items": [{"output": "mounted", "value": "mounted"}]}


def test_wrapper_passes_the_derived_seed_second(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    """A seeded wrapper calls the function with each row's seed second."""
    llm_dir = _stage(tmp_path, "llm", {"items": [{"output": "a"}, {"output": "b"}]})
    seed = {"kind": "literal", "values": ["11", "22"], "role": "seed"}
    out = _run_wrapper(
        task_runtime_path,
        "def seeded(inputs, seed):\n    return '%s-%d' % (inputs[0], seed)\n",
        [{"kind": "stage", "node": "llm"}, seed],
        {"llm": llm_dir},
        seeded=True,
    )
    assert [item["output"] for item in out["items"]] == ["a-11", "b-22"]


def test_wrapper_refuses_one_seed_for_several_rows(
    task_runtime_path: Path,
) -> None:
    """A seed column that does not hold one value per row fails."""
    plan: list[dict[str, Any]] = [{"kind": "literal", "values": ["a", "b"]}]
    plan.append({"kind": "literal", "values": ["7"], "role": "seed"})
    code = "def draw(i, seed):\n    return '%d' % seed\n"
    with pytest.raises(
        ValueError, match="op-1: seed column has 1 rows; expected one per row"
    ):
        _run_wrapper(task_runtime_path, code, plan, {}, seeded=True)


@pytest.mark.parametrize("mode", [PythonMode.ROW, PythonMode.EXPAND])
def test_wrapper_passes_a_marked_row_through_unseeded(
    task_runtime_path: Path, mode: PythonMode
) -> None:
    """A marked row keeps its slot unseeded instead of failing the task."""
    marker = {"_fail": {"op": "Parse"}}
    code = "def draw(i, seed):\n    return '%s: %d' % (i, seed)\n"
    if mode is PythonMode.EXPAND:
        code = "def draw(i, seed):\n    return ['%s: %d' % (i, seed)]\n"
    plan: list[dict[str, Any]] = [
        {"kind": "literal", "values": ["a", json.dumps(marker)]},
        {"kind": "literal", "values": ["5", json.dumps(marker)], "role": "seed"},
    ]
    out = _run_wrapper(task_runtime_path, code, plan, {}, mode=mode, seeded=True)
    # A row arrives as its tuple of decoded cells; the drawing is one element.
    assert [item["output"] for item in out["items"]] == ["('a',): 5", marker]


def test_wrapper_reads_python_and_api_upstreams(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    py_dir = _stage(tmp_path, "py", {"value": {"items": [{"output": "p"}]}})
    api_dir = _stage(tmp_path, "api", {"text": "t"})
    out = _run_wrapper(
        task_runtime_path,
        "lambda inputs: inputs[0] + inputs[1]",
        [{"kind": "stage", "node": "py"}, {"kind": "stage", "node": "api"}],
        {"py": py_dir, "api": api_dir},
    )
    assert out == {"items": [{"output": "pt", "value": "pt"}]}


def test_wrapper_flattens_rowwise_llm_grouped_item(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # A rowwise LLM upstream groups its per-row outputs back into one item
    # (FlowMesh ``_populate_table``); the ``flatten`` plan flag must expand it
    # back to one value per row so a list-mode Lambda sees N values, not one.
    llm_dir = _stage(
        tmp_path,
        "llm",
        {"items": [{"output": ["r0", "r1", "r2"]}]},
    )
    out = _run_wrapper(
        task_runtime_path,
        "lambda inputs: inputs[0]",
        [{"kind": "stage", "node": "llm", "flatten": True}],
        {"llm": llm_dir},
        mode=PythonMode.LIST,
    )
    assert out == {"items": [{"output": "r0"}, {"output": "r1"}, {"output": "r2"}]}


def test_wrapper_flattens_api_rowwise_llm_rows_list_mode(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # An API rowwise LLM fans out over ``items.rows`` (one completion per row)
    # instead of the grouped ``items.output`` list a local rowwise LLM emits.
    # The ``flatten`` plan flag must expand each row's completion to one value
    # so a list-mode Lambda sees one value per row, not one outer dict.
    llm_dir = _stage(
        tmp_path,
        "llm",
        {
            "items": [
                {
                    "rows": [
                        {
                            "json": {"choices": [{"message": {"content": "r0"}}]},
                            "text": "r0",
                        },
                        {
                            "json": {"choices": [{"message": {"content": "r1"}}]},
                            "text": "r1",
                        },
                        {
                            "json": {"choices": [{"message": {"content": "r2"}}]},
                            "text": "r2",
                        },
                    ]
                }
            ]
        },
    )
    out = _run_wrapper(
        task_runtime_path,
        "lambda inputs: inputs[0]",
        [{"kind": "stage", "node": "llm", "flatten": True}],
        {"llm": llm_dir},
        mode=PythonMode.LIST,
    )
    assert out == {"items": [{"output": "r0"}, {"output": "r1"}, {"output": "r2"}]}


def test_wrapper_flattens_api_rowwise_llm_rows_standalone(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # A standalone (row-mode) Lambda over an API rowwise LLM must also expand
    # ``items.rows`` to one completion per row, not hand the Lambda a single
    # serialized outer dict.
    llm_dir = _stage(
        tmp_path,
        "llm",
        {
            "items": [
                {
                    "rows": [
                        {
                            "json": {"choices": [{"message": {"content": "r0"}}]},
                            "text": "r0",
                        },
                        {
                            "json": {"choices": [{"message": {"content": "r1"}}]},
                            "text": "r1",
                        },
                    ]
                }
            ]
        },
    )
    out = _run_wrapper(
        task_runtime_path,
        "lambda inputs: inputs[0]",
        [{"kind": "stage", "node": "llm", "flatten": True}],
        {"llm": llm_dir},
        mode=PythonMode.ROW,
    )
    assert out == {
        "items": [{"output": "r0", "value": "r0"}, {"output": "r1", "value": "r1"}]
    }


def test_wrapper_flatten_keeps_a_list_value_as_one_value(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # A per-row value that is itself a list must stay one value per row, not be
    # expanded further. The grouped item carries one list per row.
    llm_dir = _stage(
        tmp_path,
        "llm",
        {"items": [{"output": [["a", "b"], ["c", "d"]]}]},
    )
    out = _run_wrapper(
        task_runtime_path,
        "lambda inputs: inputs[0]",
        [{"kind": "stage", "node": "llm", "flatten": True}],
        {"llm": llm_dir},
        mode=PythonMode.LIST,
    )
    assert out == {"items": [{"output": ["a", "b"]}, {"output": ["c", "d"]}]}


def test_wrapper_flatten_multiple_grouped_items(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # Several FlowMesh tables/slices each group their per-row outputs into one
    # item; flattening must expand every item, not just the first.
    llm_dir = _stage(
        tmp_path,
        "llm",
        {
            "items": [
                {"output": ["r0", "r1"]},
                {"output": ["r2", "r3"]},
            ]
        },
    )
    out = _run_wrapper(
        task_runtime_path,
        "lambda inputs: inputs[0]",
        [{"kind": "stage", "node": "llm", "flatten": True}],
        {"llm": llm_dir},
        mode=PythonMode.LIST,
    )
    assert out == {
        "items": [
            {"output": "r0"},
            {"output": "r1"},
            {"output": "r2"},
            {"output": "r3"},
        ]
    }


def test_wrapper_list_mode_reads_retrieval_stage(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    ret_dir = _stage(
        tmp_path,
        "ret",
        {
            "items": [
                {"table": {"df": json.dumps({"title": {"0": "t0"}})}},
                {"table": {"df": json.dumps({"title": {"0": "t1"}})}},
            ]
        },
    )
    out = _run_wrapper(
        task_runtime_path,
        "lambda inputs: [v[0]['title'] for v in inputs[0]]",
        [{"kind": "stage", "node": "ret"}],
        {"ret": ret_dir},
        mode=PythonMode.LIST,
        fn_name="titles",
    )
    assert out == {"items": [{"output": "t0"}, {"output": "t1"}]}


def test_wrapper_rejects_misaligned_rows(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="expected 1 or 3"):
        _run_wrapper(
            task_runtime_path,
            "lambda inputs: inputs[0]",
            [
                {"kind": "literal", "values": ["a", "b", "c"]},
                {"kind": "literal", "values": ["a", "b"]},
            ],
            {},
        )


def test_wrapper_calls_the_declared_function_or_rejects_the_mismatch(
    task_runtime_path: Path,
) -> None:
    code = "def a(inputs):\n    return 'a'\n"
    plan: list[dict[str, Any]] = [{"kind": "literal", "values": ["x"]}]
    assert _run_wrapper(task_runtime_path, code, plan, {}, fn_name="a") == {
        "items": [{"output": "a", "value": "a"}]
    }
    with pytest.raises(ValueError, match="no top-level function named 'b'"):
        _run_wrapper(task_runtime_path, code, plan, {}, fn_name="b")


def test_wrapper_whole_column_modes_decode_each_element(
    task_runtime_path: Path,
) -> None:
    item = {"table": {"df": '{"k": {"0": 1}}'}}
    plan: list[dict[str, Any]] = [{"kind": "literal", "values": [json.dumps(item)]}]
    for mode in (PythonMode.LIST, PythonMode.ALIGNED):
        out = _run_wrapper(task_runtime_path, "lambda c: c[0][0]", plan, {}, mode=mode)
        assert out == {"items": [{"output": {"k": 1}}]}


def test_wrapper_whole_column_modes_pass_each_row_decoded(
    task_runtime_path: Path,
) -> None:
    # A whole-column function receives its JSON rows already decoded, so one
    # group per row comes back as a list of lists under either mode.
    code = "def rows(columns):\n    return columns[0]\n"
    plan: list[dict[str, Any]] = [
        {"kind": "literal", "values": [json.dumps(["a", "b"]), json.dumps(["c"])]}
    ]
    for mode in (PythonMode.LIST, PythonMode.ALIGNED):
        out = _run_wrapper(task_runtime_path, code, plan, {}, fn_name="rows", mode=mode)
        assert out == {"items": [{"output": ["a", "b"]}, {"output": ["c"]}]}


def test_wrapper_aligned_mode_rejects_wrong_length(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # An aligned lambda that returns a different number of values than there are
    # rows is rejected by the wrapper.
    code = "def bad(columns):\n    return [columns[0][0]]\n"
    plan: list[dict[str, Any]] = [{"kind": "literal", "values": ["a", "b", "c"]}]
    with pytest.raises(
        ValueError, match="aligned lambda 'op-1' returned 1 values for 3 rows"
    ):
        _run_wrapper(
            task_runtime_path, code, plan, {}, fn_name="bad", mode=PythonMode.ALIGNED
        )


def test_wrapper_aligned_mode_rejects_unequal_columns(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    code = "def f(columns):\n    return columns[0]\n"
    plan: list[dict[str, Any]] = [
        {"kind": "literal", "values": ["a", "b", "c"]},
        {"kind": "literal", "values": ["x", "y"]},
    ]
    with pytest.raises(ValueError, match="expected 1 or 3"):
        _run_wrapper(
            task_runtime_path, code, plan, {}, fn_name="f", mode=PythonMode.ALIGNED
        )


def test_wrapper_treats_fn_name_as_a_label_for_a_lambda(
    task_runtime_path: Path,
) -> None:
    plan: list[dict[str, Any]] = [{"kind": "literal", "values": ["x"]}]
    out = _run_wrapper(
        task_runtime_path, "lambda inputs: inputs[0]", plan, {}, fn_name="anything"
    )
    assert out == {"items": [{"output": "x", "value": "x"}]}


def test_wrapper_expand_mode_emits_one_item_per_element_and_drops_empty(
    task_runtime_path: Path,
) -> None:
    code = "def split(row):\n    return [k for k in row[0].split(',') if k]\n"
    plan: list[dict[str, Any]] = [{"kind": "literal", "values": ["a,b", "", "c"]}]
    out = _run_wrapper(
        task_runtime_path, code, plan, {}, fn_name="split", mode=PythonMode.EXPAND
    )
    assert out == {
        "items": [
            {"output": "a", "parent": 0, "child": 0},
            {"output": "b", "parent": 0, "child": 1},
            {"output": "c", "parent": 2, "child": 0},
        ]
    }


def test_wrapper_reduce_mode_groups_rows_in_first_appearance_order(
    task_runtime_path: Path,
) -> None:
    code = "def best(rows):\n    return sorted(rows, key=lambda r: -r[0]['s'])[:2]\n"
    pairs = (("p1", 5), ("p2", 9), ("p1", 7), (1, 2), ("1", 3), ("p1", 1))
    rows = [json.dumps({"id": i, "s": s}) for i, s in pairs]
    plan: list[dict[str, Any]] = [{"kind": "literal", "values": rows}]
    out = _run_wrapper(
        task_runtime_path,
        code,
        plan,
        {},
        fn_name="best",
        mode=PythonMode.REDUCE,
        by="id",
    )
    scores = [[row[0]["s"] for row in item["output"]] for item in out["items"]]
    assert scores == [[7, 5], [9], [2], [3]]


_DF = {"id": {"0": "p1", "1": "p2"}, "s": {"0": 5, "1": 9}}
_DF_ROWS = [
    {"output": {"id": "p1", "s": 5}, "parent": 0, "child": 0},
    {"output": {"id": "p2", "s": 9}, "parent": 0, "child": 1},
]


@pytest.mark.parametrize(
    "value, expected",
    [
        ({"df": json.dumps(_DF)}, _DF_ROWS),
        ({"index": 0, "table": {"df": json.dumps(_DF)}}, _DF_ROWS),
        (
            {"table": "[1, 2]", "note": "x"},
            [{"output": {"table": "[1, 2]", "note": "x"}, "parent": 0, "child": 0}],
        ),
    ],
)
def test_wrapper_expand_mode_decodes_only_a_serialized_table(
    task_runtime_path: Path, value: dict[str, Any], expected: list[dict[str, Any]]
) -> None:
    plan: list[dict[str, Any]] = [{"kind": "literal", "values": [json.dumps(value)]}]
    code = "def rows(r):\n    return r[0] if isinstance(r[0], list) else [r[0]]\n"
    out = _run_wrapper(
        task_runtime_path, code, plan, {}, fn_name="rows", mode=PythonMode.EXPAND
    )
    assert out == {"items": expected}


def test_wrapper_reduce_mode_names_the_row_missing_its_by_path(
    task_runtime_path: Path,
) -> None:
    plan: list[dict[str, Any]] = [{"kind": "literal", "values": ['{"x": 1}']}]
    with pytest.raises(ValueError, match="group row 0 by 'patient_id'"):
        _run_wrapper(
            task_runtime_path,
            "lambda rows: 0",
            plan,
            {},
            "f",
            PythonMode.REDUCE,
            "patient_id",
        )


@pytest.mark.parametrize(
    "fields, expected",
    [
        ("mode: reduce", "Group.* reduce mode requires 'by'"),
        ("mode: row, by: id", "Group.* 'by' is only valid in reduce mode"),
    ],
)
def test_a_bad_by_names_the_op(fields: str, expected: str) -> None:
    payload = f"""
name: shapes
inputs: {{K: ["a"]}}
ops:
  - {{id: Group, op: LambdaOp, inputs: [K], {fields}, fn_name: f,
     code: "def f(rows):\\n    return rows\\n"}}
outputs: [{{name: out, ref: Group}}]
"""
    with pytest.raises(ValueError, match=expected):
        parse_yaml_payload(payload)


def test_wrapper_requires_a_function(task_runtime_path: Path) -> None:
    with pytest.raises(ValueError, match="no top-level function named 'a'"):
        _run_wrapper(task_runtime_path, "X = 1\n", [], {}, fn_name="a")


_PLAN_X: list[dict[str, Any]] = [{"kind": "literal", "values": ["x"]}]


@pytest.mark.parametrize(
    "code, output",
    [
        # A stdlib import inside the function body.
        ("def main(Dummy):\n    import math\n    return math.sqrt(16)\n", "4.0"),
        ("def main(Dummy):\n    import os\n    return os.sep\n", "/"),
        # ... and at module level, before the function.
        ("import os\ndef main(Dummy):\n    return os.sep\n", "/"),
        (
            "from collections import Counter\nN = 2\n"
            "def helper(s):\n    return Counter(s)['x'] * N\n"
            "def main(row):\n    return str(helper(row[0]))\n",
            "2",
        ),
        (
            "def main(row):\n    import datetime, statistics\n"
            "    return str(statistics.mean([1, 3]))\n",
            "2",
        ),
    ],
)
def test_wrapper_runs_stdlib_imports_and_a_preamble(
    task_runtime_path: Path, code: str, output: str
) -> None:
    out = _run_wrapper(task_runtime_path, code, _PLAN_X, {}, fn_name="main")
    # ``output`` is the textified result; ``value`` carries the raw value.
    assert out["items"][0]["output"] == output
    assert out["items"][0]["value"] == (float(output) if output == "4.0" else output)


def test_wrapper_keeps_the_restricted_namespace(task_runtime_path: Path) -> None:
    out = _run_wrapper(
        task_runtime_path,
        "def f(inputs):\n    return json.dumps([math.floor(2.5), len(inputs)])",
        [{"kind": "literal", "values": ["x"]}],
        {},
    )
    assert out == {"items": [{"output": "[2, 1]", "value": "[2, 1]"}]}
    with pytest.raises(ValueError, match="'open'.*does not provide"):
        _run_wrapper(
            task_runtime_path,
            "def f(inputs):\n    return open('/etc/passwd').read()",
            [],
            {},
        )


def test_wrapper_allows_importing_any_module_the_container_image_provides(
    task_runtime_path: Path,
) -> None:
    # The container is the isolation boundary for a standalone task: any module
    # the image provides may be imported, so __import__ is not restricted.
    out = _run_wrapper(
        task_runtime_path,
        "def f(inputs):\n    import requests\n    return requests.__name__",
        [],
        {},
    )
    assert out == {"items": [{"output": "requests", "value": "requests"}]}


def test_wrapper_imports_numpy_and_pandas_only_when_named(
    task_runtime_path: Path,
) -> None:
    out = _run_wrapper(
        task_runtime_path,
        "def f(inputs):\n    return str(np.array([1, 2]).sum() + len(pd.Series([1])))",
        [],
        {},
    )
    assert out == {"items": [{"output": "4", "value": "4"}]}


# ------------------------------------------------------------------ #
# Node prefixes, limits and scheduling
# ------------------------------------------------------------------ #


def _llm_then_lambda(**spec_fields: Any) -> Any:
    stock = input_placeholder("Stock")
    llm = llm_chat(
        [OpMessage(role="user", content=stock)],
        config=GenerationConfig(model=_MODEL),
    )
    shout = LambdaOp(
        [llm, stock],
        _shout,
        spec=LambdaSpec(fn_name="_shout", code=serialize_fn(_shout), **spec_fields),
    )
    compiled = Graph.from_ops([as_output("shouted", shout)]).compile(Stock=["NVDA"])
    return llm, shout, compiled


def test_prefixed_python_step_mounts_the_prefixed_stage() -> None:
    llm, shout, compiled = _llm_then_lambda()
    graph = RuntimeGraphBuilder().build(compiled, node_prefix="job1")

    (llm_id,) = graph.dsl_to_runtime[llm.id]
    (py_id,) = graph.dsl_to_runtime[shout.id]
    assert llm_id != llm.id and py_id != shout.id
    node = graph.nodes[py_id]
    assert node.dependencies == (llm_id,)

    fm = node.to_flowmesh_node()
    assert fm["dependsOn"] == [llm_id]
    assert fm["spec"]["data"]["plan"][0]["node"] == llm_id


def test_python_step_carries_the_declared_fn_name(task_runtime_path: Path) -> None:
    def shout(inputs: tuple[str | list[Message], ...]) -> str:
        return str(inputs[0]).upper()

    stock = input_placeholder("Stock")
    op = lambda_op([stock], shout)
    compiled = Graph.from_ops([as_output("shouted", op)]).compile(Stock=["NVDA"])
    node = RuntimeGraphBuilder().build(compiled).nodes[op.id]

    assert node.data_spec.model_dump(exclude_none=True)["fn_name"] == "shout"
    code = _spec(node)["code"]
    namespace: dict[str, Any] = {}
    runtime_mount = str(task_runtime_path)
    code = code.replace(python_step.TASK_RUNTIME_MOUNT, runtime_mount)
    exec(code, namespace)
    assert namespace["main"]({}) == {"items": [{"output": "NVDA", "value": "NVDA"}]}


def test_python_step_timeout_and_memory_reach_the_task() -> None:
    _, shout, compiled = _llm_then_lambda(timeout_s=45, memory_mb=512)
    graph = RuntimeGraphBuilder().build(compiled)
    spec = _spec(graph.nodes[shout.id])
    assert spec["timeoutSeconds"] == 45
    assert spec["resources"] == {"hardware": {"memory": "512Mi"}}

    _, own, own_compiled = _llm_then_lambda(
        image="ghcr.io/me/bench:1", gpu=GpuRequest(count=1, memory="24Gi")
    )
    own_spec = _spec(RuntimeGraphBuilder().build(own_compiled).nodes[own.id])
    assert own_spec["resources"] == {
        "hardware": {"gpu": {"count": 1, "memory": "24Gi"}}
    }


def test_python_step_defaults_carry_the_default_timeout() -> None:
    _, shout, compiled = _llm_then_lambda()
    node = RuntimeGraphBuilder().build(compiled).nodes[shout.id]
    assert (
        node.data_spec.model_dump(exclude_none=True)["timeout_s"]
        == python_step.DEFAULT_TIMEOUT_SECONDS
    )
    spec = _spec(node)
    assert spec["timeoutSeconds"] == python_step.DEFAULT_TIMEOUT_SECONDS
    assert "resources" not in spec


@pytest.mark.parametrize("fields", [{"timeout_s": 0}, {"timeout_s": 601}])
def test_lambda_spec_rejects_a_bad_timeout(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        LambdaSpec(fn_name="_shout", code=serialize_fn(_shout), **fields)


@pytest.mark.parametrize("value", [1, 10**9, True])
def test_lambda_spec_rejects_a_bad_memory_limit(value: Any) -> None:
    with pytest.raises(ValueError, match="memory_mb"):
        LambdaSpec(fn_name="_shout", code=serialize_fn(_shout), memory_mb=value)


def test_python_step_carries_image_when_set_and_omits_it_when_not() -> None:
    _, shout, compiled = _llm_then_lambda(image="ghcr.io/me/sim:latest")
    graph = RuntimeGraphBuilder().build(compiled)
    spec = _spec(graph.nodes[shout.id])
    assert spec["image"] == "ghcr.io/me/sim:latest"

    _, plain, compiled_plain = _llm_then_lambda()
    plain_spec = _spec(RuntimeGraphBuilder().build(compiled_plain).nodes[plain.id])
    assert "image" not in plain_spec


@pytest.mark.parametrize(
    "fields",
    [{"image": "ghcr.io/me/sim:latest"}, {"gpu": GpuRequest(count=1)}],
)
def test_lambda_needing_its_own_worker_read_by_an_llm_message_chain_is_rejected(
    fields: dict[str, Any],
) -> None:
    stock = input_placeholder("Stock")
    shout = LambdaOp(
        [stock],
        _shout,
        spec=LambdaSpec(fn_name="_shout", code=serialize_fn(_shout), **fields),
    )
    llm = llm_chat(
        [OpMessage(role="user", content=shout)],
        config=GenerationConfig(model=_MODEL),
    )
    compiled = Graph.from_ops([as_output("result", llm)]).compile(Stock=["NVDA"])
    with pytest.raises(ValueError, match="asks for an image or GPUs"):
        RuntimeGraphBuilder().build(compiled)


def test_image_lambda_read_by_llm_via_node_column_compiles() -> None:
    stock = input_placeholder("Stock")
    shout = LambdaOp(
        [stock],
        _shout,
        spec=LambdaSpec(
            fn_name="_shout", code=serialize_fn(_shout), image="ghcr.io/me/sim:latest"
        ),
    )
    llm = llm_chat(
        [OpMessage(role="user", content="Result: {r}")],
        config=GenerationConfig(model=_MODEL),
        rowwise_template="Result: {r}",
        rowwise_columns=build_column_table(
            [{"label": "r", "node": shout.id, "path": "items.output"}],
            "rowwise_columns",
        ),
    )
    llm.inputs.append(shout)
    compiled = Graph.from_ops([as_output("result", llm)]).compile(Stock=["NVDA"])
    graph = RuntimeGraphBuilder().build(compiled)
    assert shout.id in _python_nodes(graph)
    spec = _spec(graph.nodes[shout.id])
    assert spec["image"] == "ghcr.io/me/sim:latest"


def test_image_lambda_allows_a_larger_timeout_cap() -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        LambdaSpec(fn_name="_shout", code=serialize_fn(_shout), timeout_s=601)
    LambdaSpec(
        fn_name="_shout",
        code=serialize_fn(_shout),
        timeout_s=3600,
        image="ghcr.io/me/sim:latest",
    )
    with pytest.raises(ValueError, match="timeout_s"):
        LambdaSpec(
            fn_name="_shout",
            code=serialize_fn(_shout),
            timeout_s=3601,
            image="ghcr.io/me/sim:latest",
        )


@pytest.mark.parametrize("image", ["", "   "])
def test_lambda_spec_rejects_an_empty_image(image: str) -> None:
    with pytest.raises(ValueError, match="image"):
        LambdaSpec(fn_name="_shout", code=serialize_fn(_shout), image=image)


def test_python_step_carries_expected_runtime_when_set_and_omits_it_when_not() -> None:
    _, shout, compiled = _llm_then_lambda(expected_runtime_s=5)
    graph = RuntimeGraphBuilder().build(compiled)
    node = graph.nodes[shout.id]
    assert node.data_spec.model_dump(exclude_none=True)["expected_runtime_s"] == 5
    # The hint is planning-only and never reaches the FlowMesh task spec.
    assert "expected_runtime_s" not in _spec(node)

    _, plain, compiled_plain = _llm_then_lambda()
    plain_node = RuntimeGraphBuilder().build(compiled_plain).nodes[plain.id]
    assert "expected_runtime_s" not in plain_node.data_spec.model_dump(
        exclude_none=True
    )


def test_python_step_passes_cache_through_when_set_and_omits_it_when_not() -> None:
    _, shout, compiled = _llm_then_lambda(cache=True)
    graph = RuntimeGraphBuilder().build(compiled)
    spec = _spec(graph.nodes[shout.id])
    assert spec["cache"] is True

    _, plain, compiled_plain = _llm_then_lambda()
    plain_spec = _spec(RuntimeGraphBuilder().build(compiled_plain).nodes[plain.id])
    assert "cache" not in plain_spec


@pytest.mark.asyncio
async def test_python_steps_mount_one_shared_runtime_and_literal_blob(
    _job_storage: InMemoryJobStorage,
) -> None:
    shared = ["x" * 2000]
    graph = RuntimeGraphBuilder().build(
        Graph.from_ops(
            [
                as_output("first", lambda_op([shared], lambda inputs: inputs[0])),
                as_output("second", lambda_op([shared], lambda inputs: inputs[0])),
                as_output("third", lambda_op([["x"]], lambda inputs: inputs[0])),
            ]
        ).compile()
    )

    spec, _, _ = await FlowmeshRuntimeManager()._build_task_spec(
        request_info=RequestInfo("req", {}, {}),
        runtime_graph=graph,
    )

    runtime_key = python_step.runtime_blob().key
    (literal_key,) = [key for key in _job_storage._blobs if key != runtime_key]
    specs = [node["spec"] for node in spec["spec"]["graph"]["nodes"]]
    mounted = [blob["mountPath"] for blob in specs[0]["blobs"]]
    assert mounted == [
        python_step.TASK_RUNTIME_MOUNT,
        f"/mnt/blobs/literals/{literal_key.rsplit('/', 1)[-1]}",
    ]
    assert specs[0]["blobs"][0]["url"] == f"http://lumid-data/blobs/{runtime_key}"
    assert specs[1]["blobs"] == specs[0]["blobs"]
    assert specs[2]["blobs"] == [specs[0]["blobs"][0]]
    assert "def materialize(" not in specs[0]["code"]

    too_many: python_step.ColumnPlan = [
        ColumnPlanEntry(kind=PlanKind.LITERAL, values=[f"literal-{i}"] * 200)
        for i in range(python_step.MAX_BLOBS_PER_TASK)
    ]
    with pytest.raises(ValueError, match="limit of 16 per task"):
        python_step.flowmesh_spec(
            "task",
            PythonData(code="def f(i):\n    return i\n", fn_name="f", plan=too_many),
            _published_blobs(too_many),
        )


@pytest.mark.parametrize("bad", [1, "yes", 0.0])
def test_lambda_spec_rejects_a_non_bool_cache(bad: Any) -> None:
    with pytest.raises(ValueError, match="cache"):
        LambdaSpec(fn_name="_shout", code=serialize_fn(_shout), cache=bad)


@pytest.mark.parametrize(
    "fields",
    [
        {"expected_runtime_s": 0},
        {"expected_runtime_s": -1},
        {"expected_runtime_s": True},
        {"expected_runtime_s": "5"},
        {"expected_runtime_s": 601},
    ],
)
def test_lambda_spec_rejects_a_bad_expected_runtime(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="expected_runtime_s"):
        LambdaSpec(fn_name="_shout", code=serialize_fn(_shout), **fields)


def test_lambda_spec_expected_runtime_must_not_exceed_the_effective_timeout() -> None:
    with pytest.raises(ValueError, match="expected_runtime_s"):
        LambdaSpec(fn_name="_shout", code=serialize_fn(_shout), expected_runtime_s=601)
    with pytest.raises(ValueError, match="expected_runtime_s"):
        LambdaSpec(
            fn_name="_shout",
            code=serialize_fn(_shout),
            timeout_s=45,
            expected_runtime_s=46,
        )
    LambdaSpec(
        fn_name="_shout", code=serialize_fn(_shout), timeout_s=45, expected_runtime_s=45
    )


def test_halo_costs_a_default_python_step_at_five_percent_of_its_timeout() -> None:
    optimizer = HaloOptimizer()

    def cost(spec: PythonData) -> float:
        op = RuntimeOp(
            node_id="n",
            task_type="python",
            backend="python",
            model="",
            data_spec=spec,
        )
        return optimizer._python_exec_cost(op)

    assert cost(PythonData()) == 0.05 * python_step.DEFAULT_TIMEOUT_SECONDS == 30.0
    assert cost(PythonData(timeout_s=100)) == 5.0


def test_halo_maps_python_to_its_own_cpu_engine() -> None:
    halo = HaloOptimizer.__new__(HaloOptimizer)
    assert halo._map_engine("python", "python") == "python"


def test_python_output_items_come_from_value() -> None:
    manager = FlowmeshRuntimeManager.__new__(FlowmeshRuntimeManager)
    items = manager._resolve_output_items(
        PythonResult(exit_code=0, value={"items": [{"output": "x"}]}),
        "node",
    )
    assert items == [{"output": "x"}]
    with pytest.raises(RuntimeError, match="returned no items"):
        manager._resolve_output_items(PythonResult(exit_code=0, value={}), "node")


def _sql_stage(
    tmp_path: Path, name: str, tables: list[dict[str, dict[str, Any]]]
) -> str:
    """A SQL-shaped retrieval stage: one item per symbol row, each a serialized df."""
    return _stage(
        tmp_path,
        name,
        {"items": [{"table": {"df": json.dumps(t)}} for t in tables]},
    )


def _s3_stage(tmp_path: Path, name: str, keys: list[list[str]]) -> str:
    return _stage(
        tmp_path,
        name,
        {"items": [{"keys": k} for k in keys]},
    )


def _flatten_plan() -> list[dict[str, Any]]:
    return [
        {
            "kind": "stage",
            "node": "art",
            "path": "keys",
            "label": "art_batch",
            "grouped": True,
        },
        {
            "kind": "literal",
            "values": ["AAA", "BBB", "CCC"],
            "label": "symbol",
            "grouped": False,
        },
        {
            "kind": "stage",
            "node": "news",
            "path": "table.title",
            "label": "title",
            "grouped": True,
        },
    ]


def _flatten_inputs(
    tmp_path: Path, sizes: list[int], titles: list[list[str]]
) -> dict[str, str]:
    """Build per-symbol news/art stages; ``titles`` is one list per symbol."""
    news_tables = [
        {"title": {str(j): t for j, t in enumerate(sym_titles)}}
        for sym_titles in titles
    ]
    news = _sql_stage(tmp_path, "news", news_tables)
    art = _s3_stage(tmp_path, "art", [[f"k{j}" for j in range(s)] for s in sizes])
    return {"news": news, "art": art}


def test_flatten_renders_one_prompt_per_image_row_major(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # sizes (2, 0, 3): symbol 0 has 2 images, symbol 1 none, symbol 2 has 3.
    titles = [["t0", "t1"], [], ["t2", "t3", "t4"]]
    inputs = _flatten_inputs(tmp_path, [2, 0, 3], titles)
    out = _run_reshape(
        task_runtime_path,
        PythonMode.FLATTEN,
        _flatten_plan(),
        inputs,
        template="{symbol}: {title}",
    )
    items = out["items"]
    assert len(items) == 5
    # Row-major: row 0's two images first, then row 2's three.
    assert [i["row"] for i in items] == [0, 0, 2, 2, 2]
    assert items[0]["output"] == "AAA: t0"
    assert items[1]["output"] == "AAA: t1"
    assert items[2]["output"] == "CCC: t2"
    assert items[4]["output"] == "CCC: t4"


def test_flatten_renders_one_prompt_per_image_middle_empty(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    titles = [["t0", "t1"], ["t2", "t3", "t4"], []]
    inputs = _flatten_inputs(tmp_path, [2, 3, 0], titles)
    out = _run_reshape(
        task_runtime_path,
        PythonMode.FLATTEN,
        _flatten_plan(),
        inputs,
        template="{symbol}: {title}",
    )
    items = out["items"]
    assert len(items) == 5
    assert [i["row"] for i in items] == [0, 0, 1, 1, 1]


def test_flatten_rejects_group_size_mismatch(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # 3 symbols; row 0 has 4 news titles but only 3 art keys -> grouped size mismatch.
    news = _sql_stage(
        tmp_path,
        "news",
        [
            {"title": {"0": "t0", "1": "t1", "2": "t2", "3": "t3"}},
            {"title": {"0": "t4"}},
            {"title": {"0": "t5"}},
        ],
    )
    art = _s3_stage(tmp_path, "art", [["k0", "k1", "k2"], ["k3"], ["k4"]])
    inputs = {"news": news, "art": art}
    with pytest.raises(ValueError, match="row 0 has 4 values; expected 3"):
        _run_reshape(task_runtime_path, PythonMode.FLATTEN, _flatten_plan(), inputs)


def test_flatten_rejects_missing_key(task_runtime_path: Path, tmp_path: Path) -> None:
    news = _sql_stage(tmp_path, "news", [{"title": {"0": "t0", "1": "t1"}}])
    # art item carries no "keys" key -> _walk_path raises naming node and path.
    art = _stage(tmp_path, "art", {"items": [{"nokeys": []}]})
    inputs = {"news": news, "art": art}
    with pytest.raises(ValueError, match="missing 'keys'"):
        _run_reshape(task_runtime_path, PythonMode.FLATTEN, _flatten_plan(), inputs)


def test_flatten_checks_grouped_columns_against_image_counts(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # The image column (first) has groups [2, 1]; the title column has [2, 2],
    # so row 1's title count (2) mismatches the image count (1).
    news = _sql_stage(
        tmp_path,
        "news",
        [
            {"title": {"0": "t0", "1": "t1"}},
            {"title": {"0": "t2", "1": "t3"}},
        ],
    )
    art = _s3_stage(tmp_path, "art", [["k0", "k1"], ["k2"]])
    plan: list[dict[str, Any]] = [
        {
            "kind": "stage",
            "node": "art",
            "path": "keys",
            "label": "art_batch",
            "grouped": True,
        },
        {
            "kind": "stage",
            "node": "news",
            "path": "table.title",
            "label": "title",
            "grouped": True,
        },
    ]
    inputs = {"news": news, "art": art}
    with pytest.raises(ValueError, match="row 1 has 2 values; expected 1"):
        _run_reshape(task_runtime_path, PythonMode.FLATTEN, plan, inputs)


def test_flatten_with_only_literal_symbol_emits_prompts_without_image_text(
    task_runtime_path: Path,
    tmp_path: Path,
) -> None:
    # Images [2, 1] and only a literal symbol column: 3 prompts, rows [0,0,1],
    # and no image content is rendered into the prompt.
    art = _s3_stage(tmp_path, "art", [["k0", "k1"], ["k2"]])
    plan: list[dict[str, Any]] = [
        {
            "kind": "stage",
            "node": "art",
            "path": "keys",
            "label": "art_batch",
            "grouped": True,
        },
        {
            "kind": "literal",
            "values": ["AAA", "BBB"],
            "label": "symbol",
            "grouped": False,
        },
    ]
    out = _run_reshape(
        task_runtime_path, PythonMode.FLATTEN, plan, {"art": art}, template="{symbol}"
    )
    items = out["items"]
    assert len(items) == 3
    assert [i["row"] for i in items] == [0, 0, 1]
    assert items[0]["output"] == "AAA"
    assert items[1]["output"] == "AAA"
    assert items[2]["output"] == "BBB"
    assert all("k0" not in i["output"] and "k1" not in i["output"] for i in items)


def test_regroup_groups_outputs_back_per_symbol(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # flatten produced 5 prompts with rows [0,0,2,2,2]; regroup must give 3 groups.
    infer = _stage(
        tmp_path,
        "infer",
        {
            "items": [
                {"output": "o0"},
                {"output": "o1"},
                {"output": "o2"},
                {"output": "o3"},
                {"output": "o4"},
            ]
        },
    )
    flatten = _stage(
        tmp_path,
        "flatten",
        {
            "items": [
                {"output": "p", "row": 0},
                {"output": "p", "row": 0},
                {"output": "p", "row": 2},
                {"output": "p", "row": 2},
                {"output": "p", "row": 2},
            ]
        },
    )
    news = _sql_stage(
        tmp_path,
        "news",
        [
            {"title": {"0": "t0", "1": "t1"}},
            {"title": {}},
            {"title": {"0": "t2", "1": "t3", "2": "t4"}},
        ],
    )
    plan: list[dict[str, Any]] = [
        {"kind": "stage", "node": "infer"},
        {"kind": "stage", "node": "flatten", "path": "row"},
        {"kind": "stage", "node": "news", "path": "table.title", "grouped": True},
    ]
    out = _run_reshape(
        task_runtime_path,
        PythonMode.REGROUP,
        plan,
        {"infer": infer, "flatten": flatten, "news": news},
    )
    assert out == {
        "items": [
            {"output": ["o0", "o1"]},
            {"output": []},
            {"output": ["o2", "o3", "o4"]},
        ]
    }


def test_regroup_rejects_row_out_of_range(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    infer = _stage(tmp_path, "infer", {"items": [{"output": "o0"}]})
    flatten = _stage(tmp_path, "flatten", {"items": [{"output": "p", "row": 5}]})
    news = _sql_stage(
        tmp_path,
        "news",
        [{"title": {"0": "t0"}}, {"title": {"0": "t1"}}, {"title": {"0": "t2"}}],
    )
    plan: list[dict[str, Any]] = [
        {"kind": "stage", "node": "infer"},
        {"kind": "stage", "node": "flatten", "path": "row"},
        {"kind": "stage", "node": "news", "path": "table.title", "grouped": True},
    ]
    with pytest.raises(ValueError, match="row 5 out of range for 3 symbols"):
        _run_reshape(
            task_runtime_path,
            PythonMode.REGROUP,
            plan,
            {"infer": infer, "flatten": flatten, "news": news},
        )


def test_regroup_rejects_output_count_mismatch(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    infer = _stage(tmp_path, "infer", {"items": [{"output": "o0"}]})
    flatten = _stage(
        tmp_path,
        "flatten",
        {"items": [{"output": "p", "row": 0}, {"output": "p", "row": 0}]},
    )
    news = _sql_stage(tmp_path, "news", [{"title": {"0": "t0", "1": "t1", "2": "t2"}}])
    plan: list[dict[str, Any]] = [
        {"kind": "stage", "node": "infer"},
        {"kind": "stage", "node": "flatten", "path": "row"},
        {"kind": "stage", "node": "news", "path": "table.title", "grouped": True},
    ]
    with pytest.raises(ValueError, match="1 outputs but 2 rows"):
        _run_reshape(
            task_runtime_path,
            PythonMode.REGROUP,
            plan,
            {"infer": infer, "flatten": flatten, "news": news},
        )


def test_retrieval_param_paths_resolve_against_python_result() -> None:
    """The emitted retrieval param path must resolve against a python step's
    PythonResult-shaped result (``{"value": {"items": [...]}}``), so a wrong
    path fails the way it fails in FlowMesh."""
    stock = input_placeholder("Stock")
    terms = lambda_op([stock], lambda inputs: str(inputs[0]).upper())
    retrieval = retrieval_op(
        data_spec={
            "type": "lumid",
            "mode": "sql",
            "template": "SELECT * FROM t WHERE q = :q",
            "params": [
                {"label": "whole", "node": terms.id, "path": "items.output"},
            ],
        },
        inputs=[terms],
    )
    llm = llm_chat(
        [
            OpMessage(role="user", content=terms),
            OpMessage(role="user", content=retrieval),
        ],
        config=GenerationConfig(model=_MODEL),
    )
    compiled = Graph.from_ops([as_output("result", llm)]).compile(Stock=["NVDA"])
    graph = RuntimeGraphBuilder().build(compiled)

    params = graph.nodes[retrieval.id].data_spec.model_dump(exclude_none=True)["params"]
    (whole,) = [p for p in params if p.get("label") == "whole"]

    # The whole-item read maps to the python step's textified output.
    assert whole["path"] == "value.items.output"
    result = {"value": {"items": [{"output": "NVDA", "value": {"field": "x"}}]}}
    assert walk(result, DotPath(whole["path"]).parts) == ["NVDA"]


def _flowmesh_walk(value: Any, expr: str) -> Any:
    """Resolve ``expr`` against a result with FlowMesh's graph-template walker
    semantics: attribute access maps over lists of dicts and never JSON-decodes
    strings (a JSON string is opaque, so a field path into it fails)."""
    parts = DotPath(expr).parts
    for token in parts[1:]:
        if isinstance(value, dict) and token in value:
            value = value[token]
        elif isinstance(value, list) and all(
            isinstance(v, dict) and token in v for v in value
        ):
            value = [v[token] for v in value]
        else:
            raise KeyError(
                f"{token} in {parts} is not a valid key - "
                f"{type(value).__name__}, {value}"
            )
    return value


def test_row_wrapper_field_path_resolves_without_json_decode(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    # A row-mode LambdaOp whose result is a dict must expose the raw value so a
    # prompt field ref can read a field of it. FlowMesh's graph-template walker
    # never JSON-decodes strings, so the step must emit the raw value under its
    # own key (``value``) rather than only the textified ``output``.
    out = _run_wrapper(
        task_runtime_path,
        "def q(row):\n    return {'question': 'what?'}\n",
        [{"kind": "literal", "values": ["x"]}],
        {},
    )
    assert _flowmesh_walk(out, "value.items.value.question") == ["what?"]


def _chain_code(members):
    return python_step.chain_source(
        [(n, python_step.step_code(n, s, s.plan)) for n, s in members]
    )


def _sdk_stage(tmp_path: Path, name: str, value: Any) -> str:
    stage = tmp_path / name
    stage.mkdir()
    env = ResultEnvelope(task_id="t", result=PythonResult(exit_code=0, value=value))
    (stage / "results.json").write_text(env.model_dump_json())
    return str(stage)


def test_fused_chain_matches_members(task_runtime_path: Path, tmp_path: Path) -> None:
    def step(node, code, plan, mode=None):
        return node, PythonData(
            code=code, fn_name="f", mode=mode, timeout_omitted=True, plan=_entries(plan)
        )

    def run(pair, inputs):
        ns: dict[str, Any] = {}
        code = python_step.step_code(pair[0], pair[1], pair[1].plan)
        exec(code.replace(python_step.TASK_RUNTIME_MOUNT, str(task_runtime_path)), ns)
        return ns["main"](inputs)

    def run_chain(members, inputs):
        ns: dict[str, Any] = {}
        code = _chain_code(members)
        exec(code.replace(python_step.TASK_RUNTIME_MOUNT, str(task_runtime_path)), ns)
        return ns["main"](inputs)

    def compare(a, b, inputs):
        one = run(a, inputs)
        exp = run(b, {a[0]: _sdk_stage(tmp_path, a[0], one)})
        assert run_chain([a, b], inputs) == exp
        return exp

    src = {"src": _stage(tmp_path, "src", {"items": [{"output": {"k": "v"}}]})}
    for i, (mode, c1, c2, path) in enumerate(
        [
            (None, "str(x[0])", "str(x[0]).upper()", None),
            (PythonMode.LIST, "[x[0]]*2", "json.dumps(x)", "output.k"),
            (PythonMode.LIST, "[[x[0]]]", "json.dumps(x)", "output.k"),
        ]
    ):
        plan = {"kind": "stage", "node": "src", **({"path": path} if path else {})}
        a = step(f"a{i}", f"def f(x): return {c1}", [plan], mode)
        b = step(
            "t", f"def f(x): return {c2}", [{"kind": "stage", "node": f"a{i}"}], mode
        )
        compare(a, b, src)

    first = step("f1", "def f(x): return [{'x': 1}]", [], PythonMode.LIST)
    whole = {"kind": "stage", "node": "f1", "whole": True}
    code = "def f(c):\n a, b = c\n a[0]['x'] = 2\n return [str(b[0]['x'])]"
    second = step("s", code, [whole, whole], PythonMode.LIST)
    exp = compare(first, second, {})
    assert exp == {"items": [{"output": "1"}]}

    m = str(tmp_path / "ran")
    code = f"import pathlib as p\ndef f(x):\n p.Path({m!r}).write_text('x')\n return []"
    tail = step("tail", code, [], PythonMode.LIST)
    bad = step("bad", "def f(x): return [{1, 2}]", [], PythonMode.LIST)
    with pytest.raises(RuntimeError, match="chain member bad failed"):
        run_chain([bad, tail], {})
    assert not Path(m).exists()
    assert run(tail, {}) == {"items": []} and Path(m).exists()
    crt = lambda_task_helpers.canonical_result_text
    text = crt({"items": [{"output": {float("nan"): 1, "x": float("nan")}}]})
    assert '"NaN"' in text and '"x": null' in text
    with pytest.raises(UnicodeEncodeError):
        crt({"items": [{"output": {"x": "a\ud800b"}}]})

    task_runtime_path = task_runtime_path.with_name("p.py")
    w = "\n_o=_column\ndef _column(e,i,r,stored=None):\n"
    w += " assert len(stored or ())<2\n return _o(e,i,r,stored)\n"
    task_runtime_path.write_text(python_step.runtime_blob().body.decode() + w)
    st = {"kind": "stage", "node": "s"}
    p3 = step("p3", "def f(x): return [x[0][0]]", [st] * 2, PythonMode.LIST)
    assert run_chain([first, second, p3], {}) == exp


def test_batch_spec_runs_lanes_independently(
    task_runtime_path: Path, tmp_path: Path
) -> None:
    def run(code, inputs):
        ns: dict[str, Any] = {}
        exec(code.replace(python_step.TASK_RUNTIME_MOUNT, str(task_runtime_path)), ns)
        return ns["main"](inputs)

    def mk(code, node):
        plan = [] if not node else [{"kind": "stage", "node": node}]
        return PythonData(
            code=code,
            fn_name="f",
            mode=PythonMode.LIST,
            timeout_omitted=True,
            plan=_entries(plan),
        )

    def single(n, d, inputs):
        return run(python_step.step_code(n, d, d.plan), inputs)

    lanes = [
        [
            (f"p{i}", mk("def f(x): return [x[0][0]]", f"s{i}")),
            (f"t{i}", mk("def f(x): return [str(x[0]) + '!']", f"p{i}")),
        ]
        for i in (0, 1)
    ]
    spec = python_step.batch_spec(lanes, _published_blobs(lanes[0][0][1].plan))
    assert spec["timeoutSeconds"] == 2400 and len(spec["inputs"]) == 2
    inputs = {
        f"s{i}": _sdk_stage(tmp_path, f"s{i}", {"items": [{"output": x}]})
        for i, x in ((0, "a"), (1, "b"))
    }
    out = run(spec["code"], inputs)
    for i, [(pn, p), (tn, t)] in enumerate(lanes):
        mid = _sdk_stage(tmp_path, f"p{i}", single(pn, p, inputs))
        exp = single(tn, t, {**inputs, f"p{i}": mid})
        assert out["lanes"][f"q{i}"] == exp
    assert out["lanes"]["q0"] == {"items": [{"output": "['a']!"}]}
    assert out["lanes"]["q1"] == {"items": [{"output": "['b']!"}]}
    bad = mk("def f(x): raise ValueError('boom')", "")
    with pytest.raises(RuntimeError, match="batch member bad failed: boom"):
        run(
            python_step.batch_spec(
                [[("bad", bad)], [("t0", lanes[0][1][1])]], _published_blobs(bad.plan)
            )["code"],
            inputs,
        )
    code = "def f(c): return [str(v) for v in c[0]]"
    s0 = mk(code, "t")
    blobs = _published_blobs(s0.plan)
    prod = {f"q{i}": {"items": [{"output": v}]} for i, v in enumerate("ab")}
    stage = _sdk_stage(tmp_path, "rep", {"lanes": prod})
    spec = python_step.flowmesh_spec("c", s0, blobs, tails={"t": ("rep", "q1")})
    assert spec["inputs"] == [{"stage": "rep"}]
    assert run(spec["code"], {"rep": stage}) == {"items": [{"output": "b"}]}
    empty = _sdk_stage(tmp_path, "e", {"lanes": {"q1": {"items": []}}})
    assert run(spec["code"], {"rep": empty}) == {"items": []}
    with pytest.raises(ValueError, match="lane 'q9' for consumer"):
        miss = python_step.flowmesh_spec("c", s0, blobs, tails={"t": ("rep", "q9")})
        run(miss["code"], {"rep": stage})
    malformed: list[tuple[Any, str]] = [([], "malformed")]
    envs: list[Any] = [
        {"result": {"value": {"lanes": {"q1": {"text": "a"}}}}},
        {"result": {"value": {"lanes": {"q1": {"value": {"items": []}}}}}},
        {"result": {"value": {"lanes": {"q1": {}}}}},
    ]
    malformed += [(env, "q1.*consumer 'c'") for env in envs]
    for i, (env, msg) in enumerate(malformed):
        d = tmp_path / f"b{i}"
        d.mkdir()
        (d / "results.json").write_text(json.dumps(env))
        with pytest.raises(ValueError, match=msg):
            run(spec["code"], {"rep": str(d)})
    cross = python_step.batch_spec(
        [[("c0", mk(code, "A"))], [("c1", mk(code, "B"))]],
        blobs,
        tails={"A": ("rep", "q1"), "B": ("rep", "q0")},
    )
    assert cross["inputs"] == [{"stage": "rep"}]
    got = run(cross["code"], {"rep": stage})["lanes"]
    assert got == {
        "q0": {"items": [{"output": "b"}]},
        "q1": {"items": [{"output": "a"}]},
    }
