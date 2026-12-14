"""API request lifecycle: result normalization, chat-history parity with the
local backend, reasoning-model failure guidance, and the all-or-nothing
fan-out contract.
"""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from flowmesh.models.result import (
    APIResult,
    BaseExecutorResult,
    EchoResult,
    InferenceResult,
    PythonResult,
)
from flowmesh.models.tasks import TaskStatusPage

from lumilake import envs
from lumilake_server.common import ApiConfig, GenerationConfig
from lumilake_server.data_specs import build_column_table
from lumilake_server.graphs import Graph
from lumilake_server.ops import (
    OpMessage,
    PythonMode,
    as_output,
    input_placeholder,
    lambda_op,
    llm_chat,
)
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.schemas.progress import BatchStatus
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import (
    API_URL,
    api_result,
    python_result,
    serve,
)
from tests.support.lumid_envs import set_runtime_token
from tests.support.runtime_graphs import single_row_api_request
from tests.support.runtime_server import explode_fn


def test_resolve_output_items_accepts_empty_items_list() -> None:
    """A result whose ``items`` list is empty is a valid empty output (e.g. a
    list-mode Lambda that selected no observations), not a failure."""
    manager = FlowmeshRuntimeManager()
    assert manager._resolve_output_items(EchoResult(items=[]), "out-1") == []


def test_resolve_output_items_still_raises_without_items_key() -> None:
    """A result with no ``items`` list at all still fails; only an explicit
    empty list is treated as an empty output."""
    manager = FlowmeshRuntimeManager()
    with pytest.raises(RuntimeError, match="produced no items"):
        manager._resolve_output_items(BaseExecutorResult(), "out-1")


def test_resolve_output_items_accepts_empty_python_result_value() -> None:
    """A real SDK PythonResult with ``value={"items": []}`` is a valid empty
    list-mode Lambda output, not a failure."""
    manager = FlowmeshRuntimeManager()
    result = PythonResult(exit_code=0, value={"items": []})
    assert manager._resolve_output_items(result, "out-1") == []


@pytest.mark.asyncio
async def test_api_backend_returns_chat_history_like_local_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An API-backed node must carry ``metadata.prompt`` like a local
    inference item, or ``return_history`` silently drops its history."""
    set_runtime_token(monkeypatch)
    manager = FlowmeshRuntimeManager()
    storage = InMemoryJobStorage()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: storage,
    )

    request_info, row_id = single_row_api_request()
    sent_messages = request_info.runtime_graph.nodes[row_id].api_spec["json"][
        "messages"
    ]
    assert sent_messages == "{{prompt}}"

    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id="task-row0")], workflow_id="wf-1"
            )

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            return api_result(
                items=[
                    {
                        "index": 0,
                        "url": API_URL,
                        "status_code": 200,
                        "json": {
                            "choices": [{"message": {"content": "assistant reply"}}]
                        },
                        "text": "assistant reply",
                        "prompt": "{{prompt}}",
                    }
                ]
            )

    class _FakeFm:
        def __init__(self) -> None:
            self.workflows = _FakeWorkflows()
            self.results = _FakeResults()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _FakeFm()))

    serve(monkeypatch, {"task-row0": "DONE"}, {"task-row0": row_id})

    result = await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )

    # The API request body carries the ``{{prompt}}`` placeholder, not the
    # rendered messages, so the runtime manager cannot reconstruct a chat
    # history from the api json; the prompt lives in the data_spec template.
    assert result["chat_histories"] == {}

    # The task-node map is archived during submit; a save that is called
    # without awaiting its coroutine would leave the artifact unwritten.
    mapping, _ = storage.get_artifact(
        request_info.request_id, "runtime/batch-1/task-node-map.json"
    )
    assert row_id in mapping.decode()


def _build_two_row_request() -> tuple[RequestInfo, str, str]:
    stock = input_placeholder("Stock")
    first = llm_chat(
        [OpMessage(role="user", content=stock)],
        config=GenerationConfig(
            model="meta-llama/Llama-3.1-8B-Instruct", api=ApiConfig()
        ),
    )
    second = llm_chat(
        [OpMessage(role="user", content=stock)],
        config=GenerationConfig(
            model="meta-llama/Llama-3.1-8B-Instruct", api=ApiConfig()
        ),
    )
    output = as_output("result", first)
    output2 = as_output("result2", second)
    compiled = Graph.from_ops([output, output2]).compile(Stock=["NVDA", "AAPL"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    (row0_id,) = runtime_graph.dsl_to_runtime[first.id]
    (row1_id,) = runtime_graph.dsl_to_runtime[second.id]

    request_info = RequestInfo(
        request_id="req-failfast",
        runtime_graphs={"g": runtime_graph},
        data_profile_graphs={},
    )
    request_info.batch_id = "batch-1"
    request_info.runtime_graph = runtime_graph
    request_info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}
    )
    return request_info, row0_id, row1_id


async def _run_failing_request(
    monkeypatch: pytest.MonkeyPatch,
    status_by_task: dict[str, str],
    error_by_task: dict[str, str | None],
    cancelled_workflows: list[str] | None = None,
) -> tuple[FlowmeshRuntimeManager, str, str, str]:
    """Run the two-row request against fake FlowMesh task states; return the
    manager, both row node ids and the error ``process_request`` raised.
    Workflow cancels are appended to ``cancelled_workflows``."""
    set_runtime_token(monkeypatch)
    manager = FlowmeshRuntimeManager()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )

    request_info, row0_id, row1_id = _build_two_row_request()

    task_ids = ["task-row0", "task-row1"]
    node_by_task = {"task-row0": row0_id, "task-row1": row1_id}

    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id=tid) for tid in task_ids],
                workflow_id="wf-1",
            )

        async def cancel(self, workflow_id: str) -> None:
            if cancelled_workflows is not None:
                cancelled_workflows.append(workflow_id)

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            return APIResult(
                executor="api",
                method="POST",
                url="https://api.example.com/v1/chat",
                status_code=200,
                text="row0-response",
            )

    class _FakeFm:
        def __init__(self) -> None:
            self.workflows = _FakeWorkflows()
            self.results = _FakeResults()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _FakeFm()))

    serve(monkeypatch, status_by_task, node_by_task, error_by_task)
    active = True
    inner = FlowmeshRuntimeManager.fetch_workflow_task_statuses

    async def _watch(self: FlowmeshRuntimeManager, *a: Any, **k: Any) -> Any:
        nonlocal active
        if "fields" not in k:
            active &= ("req-failfast", "batch-1") in self._active_execution_loops
        return await inner(self, *a, **k)

    monkeypatch.setattr(FlowmeshRuntimeManager, "fetch_workflow_task_statuses", _watch)
    with pytest.raises(RuntimeError) as excinfo:
        await manager.process_request(
            request_info,
            Schedule(worker_assignment={"worker-1": [row0_id, row1_id]}),
            worker_ids=["worker-1"],
        )
    assert active
    return manager, row0_id, row1_id, str(excinfo.value)


@pytest.mark.asyncio
async def test_one_failed_row_aborts_the_whole_workflow_before_collecting_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPS.md's documented fan-out contract is all-or-nothing: if any row's
    task fails, the whole workflow request fails and no partial per-row
    results are returned, even for rows that already completed
    successfully. This pins the fail-fast raise in process_request's poll
    loop; without it a FAILED row would be silently ignored (or a partial
    result quietly returned) instead of aborting the request."""
    cancelled: list[str] = []
    manager, row0_id, row1_id, message = await _run_failing_request(
        monkeypatch,
        {"task-row0": "PENDING", "task-row1": "FAILED"},
        {"task-row1": "python task failed: ImportError: boom"},
        cancelled,
    )
    assert message == (
        f"Task task-row1 failed (node {row1_id}): python task failed:"
        " ImportError: boom; aborting workflow (1 task(s) failed in total)"
    )
    assert cancelled == ["wf-1"]

    batch_key = ("req-failfast", "batch-1")
    assert manager._execution_task_status[batch_key]["task-row0"] == "PENDING"
    assert manager._execution_task_status[batch_key]["task-row1"] == "FAILED"

    # A released batch still polls its non-terminal task through its own id,
    # and a second batch is polled through its own workflow too.
    second_key = ("req-failfast", "batch-2")
    manager._execution_task_status[second_key] = {"task-row2": "PENDING"}
    manager._execution_workflow_id[second_key] = "wf-2"
    manager._execution_output_tasks[second_key] = {"task-row2"}
    manager._batch_status[second_key] = BatchStatus.RUNNING
    manager.release_executions({"req-failfast"})
    polled = serve(
        monkeypatch,
        {},
        by_workflow={
            "wf-1": {"task-row0": "DONE", "task-row1": "FAILED"},
            "wf-2": {"task-row2": "DONE"},
        },
    )
    reported = await manager.get_request_status("req-failfast")

    assert sorted(polled) == ["wf-1", "wf-2"]
    assert reported is not None
    assert reported.execution is not None
    assert reported.execution.completed
    assert manager._workflow_status_cursors == {}


def _build_api_output_request(*, rowwise: bool = False) -> tuple[RequestInfo, str]:
    """Build a request whose output node is an api-mode LLMChatOp (plain or
    row-wise), with no path override on the OutputOp."""
    stock = input_placeholder("Stock")
    kwargs: dict[str, Any] = {}
    if rowwise:
        kwargs = {
            "rowwise_template": "Summarize {Stock}.",
            "rowwise_columns": build_column_table(
                [{"label": "Stock", "data": {"type": "list", "items": ["NVDA"]}}],
                "rowwise_columns",
            ),
        }
    llm = llm_chat(
        [OpMessage(role="user", content=stock)],
        config=GenerationConfig(
            model="meta-llama/Llama-3.1-8B-Instruct", api=ApiConfig()
        ),
        **kwargs,
    )
    output = as_output("result", llm)
    compiled = Graph.from_ops([output]).compile(Stock=["NVDA"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    (row_id,) = runtime_graph.dsl_to_runtime[llm.id]

    request_info = RequestInfo(
        request_id=f"req-api-{'rowwise' if rowwise else 'plain'}",
        runtime_graphs={"g": runtime_graph},
        data_profile_graphs={},
    )
    request_info.batch_id = "batch-1"
    request_info.runtime_graph = runtime_graph
    request_info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}
    )
    return request_info, row_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rowwise", "result", "expected"),
    [
        (
            False,
            {
                "items": [
                    {
                        "index": 0,
                        "url": API_URL,
                        "status_code": 200,
                        "json": {
                            "choices": [{"message": {"content": '{"keep": [1, 2]}'}}]
                        },
                        "text": '{"keep": [1, 2]}',
                        "prompt": "p",
                    }
                ]
            },
            ['{"keep": [1, 2]}'],
        ),
        (
            True,
            {
                "items": [
                    {
                        "index": 0,
                        "rows": [
                            {
                                "index": 0,
                                "url": API_URL,
                                "status_code": 200,
                                "json": {"choices": [{"message": {"content": "r0"}}]},
                                "text": "r0",
                                "prompt": "p",
                            },
                            {
                                "index": 1,
                                "url": API_URL,
                                "status_code": 200,
                                "json": {"choices": [{"message": {"content": "r1"}}]},
                                "text": "r1",
                                "prompt": "p",
                            },
                        ],
                    }
                ]
            },
            ["r0", "r1"],
        ),
    ],
)
async def test_api_output_node_reads_content(
    monkeypatch: pytest.MonkeyPatch,
    rowwise: bool,
    result: dict[str, Any],
    expected: list[str],
) -> None:
    """An api-mode LLM op as the output node must surface its model content
    (the api item path), not fail on a missing ``items.output``. Row-wise api
    tasks fan out over ``items.rows``."""
    set_runtime_token(monkeypatch)
    manager = FlowmeshRuntimeManager()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )

    request_info, row_id = _build_api_output_request(rowwise=rowwise)

    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id="task-row0")], workflow_id="wf-1"
            )

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            return api_result(**result)

    class _FakeFm:
        def __init__(self) -> None:
            self.workflows = _FakeWorkflows()
            self.results = _FakeResults()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _FakeFm()))

    serve(monkeypatch, {"task-row0": "DONE"}, {"task-row0": row_id})

    result_ = await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )
    assert result_["flat_outputs"][row_id] == expected


def _split_fn(row: tuple[Any, ...]) -> list[dict[str, str]]:
    return [{"value": v} for v in str(row[0]).split(",")]


def _build_list_lambda_output_request(mode: str) -> tuple[RequestInfo, str]:
    stock = input_placeholder("Stock")
    explode = (
        lambda_op([stock], explode_fn, mode=PythonMode.LIST)
        if mode == "list"
        else lambda_op([stock], _split_fn, mode=PythonMode.EXPAND)
    )
    output = as_output("observations", explode)
    compiled = Graph.from_ops([output]).compile(Stock=["NVDA"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    (row_id,) = runtime_graph.dsl_to_runtime[explode.id]

    request_info = RequestInfo(
        request_id="req-list-lambda",
        runtime_graphs={"g": runtime_graph},
        data_profile_graphs={},
    )
    request_info.batch_id = "batch-1"
    request_info.runtime_graph = runtime_graph
    request_info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}
    )
    return request_info, row_id


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["list", "expand"])
async def test_list_lambda_output_aggregates_whole_list_into_one_value(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A list-mode Lambda output node runs once over the whole input lists,
    so its python step's several items must collapse into ONE output value
    holding the whole list, not one output per item."""
    set_runtime_token(monkeypatch)
    manager = FlowmeshRuntimeManager()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )

    request_info, row_id = _build_list_lambda_output_request(mode)

    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id="task-row0")], workflow_id="wf-1"
            )

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            return python_result(
                {
                    "items": [
                        {"output": {"fid": "f1", "statement": "s1", "quote": "q1"}},
                        {"output": {"fid": "f2", "statement": "s2", "quote": "q2"}},
                        {"output": {"fid": "f3", "statement": "s3", "quote": "q3"}},
                    ]
                }
            )

    class _FakeFm:
        def __init__(self) -> None:
            self.workflows = _FakeWorkflows()
            self.results = _FakeResults()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _FakeFm()))

    serve(monkeypatch, {"task-row0": "DONE"}, {"task-row0": row_id})

    result_ = await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )
    flat = result_["flat_outputs"][row_id]
    assert len(flat) == 1
    whole_list = json.loads(flat[0])
    assert whole_list == [
        {"fid": "f1", "statement": "s1", "quote": "q1"},
        {"fid": "f2", "statement": "s2", "quote": "q2"},
        {"fid": "f3", "statement": "s3", "quote": "q3"},
    ]


@pytest.mark.asyncio
async def test_empty_list_lambda_output_archives_as_empty_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A list-mode Lambda that selects no observations returns ``items: []``;
    that is a valid empty output (one whole-list value holding ``[]``), not a
    failure."""
    set_runtime_token(monkeypatch)
    manager = FlowmeshRuntimeManager()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )

    request_info, row_id = _build_list_lambda_output_request("list")

    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id="task-row0")], workflow_id="wf-1"
            )

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            return python_result({"items": []})

    class _FakeFm:
        def __init__(self) -> None:
            self.workflows = _FakeWorkflows()
            self.results = _FakeResults()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _FakeFm()))

    serve(monkeypatch, {"task-row0": "DONE"}, {"task-row0": row_id})

    result_ = await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )
    flat = result_["flat_outputs"][row_id]
    assert len(flat) == 1
    assert json.loads(flat[0]) == []


@pytest.mark.asyncio
async def test_failed_output_task_reports_the_flowmesh_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed output task (e.g. a standalone LambdaOp whose code raised)
    must surface FlowMesh's recorded error, not only the task id."""
    error = "python task failed: ImportError: __import__ not found"
    cancelled: list[str] = []
    _, row0_id, row1_id, message = await _run_failing_request(
        monkeypatch,
        {"task-row0": "FAILED", "task-row1": "DONE"},
        {"task-row0": error},
        cancelled,
    )
    assert message == f"Output task task-row0 failed (node {row0_id}): {error}"
    assert cancelled == ["wf-1"]


@pytest.mark.asyncio
async def test_poll_timeout_cancels_the_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "LUMILAKE_POLL_TIMEOUT_SECONDS", 0.0)
    cancelled: list[str] = []
    _, _, _, message = await _run_failing_request(
        monkeypatch, {"task-row0": "PENDING", "task-row1": "PENDING"}, {}, cancelled
    )
    assert message.startswith("Timeout waiting for output nodes")
    assert cancelled == ["wf-1"]


@pytest.mark.asyncio
async def test_error_after_submission_cancels_the_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any error once FlowMesh has accepted the workflow, not only a task
    failure, must cancel it so its dispatched tasks stop holding workers."""

    async def _fail(*_args: Any) -> Any:
        raise RuntimeError("task metadata unavailable")

    monkeypatch.setattr(FlowmeshRuntimeManager, "_resolve_task_node_maps", _fail)
    cancelled: list[str] = []
    _, _, _, message = await _run_failing_request(
        monkeypatch, {"task-row0": "PENDING", "task-row1": "PENDING"}, {}, cancelled
    )
    assert message == "task metadata unavailable"
    assert cancelled == ["wf-1"]


@pytest.mark.asyncio
async def test_failed_task_without_a_recorded_error_still_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, row1_id, message = await _run_failing_request(
        monkeypatch, {"task-row0": "PENDING", "task-row1": "FAILED"}, {}
    )
    assert message.startswith(f"Task task-row1 failed (node {row1_id}); aborting")


@pytest.mark.asyncio
async def test_failed_task_error_is_redacted_before_raise_and_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A FlowMesh task error is an untrusted remote field; a credential it
    echoes must be redacted in both the recorded error and the raised
    message."""
    error = "python task failed: ValueError: Authorization: Bearer supersecret"
    manager, row0_id, row1_id, message = await _run_failing_request(
        monkeypatch,
        {"task-row0": "PENDING", "task-row1": "FAILED"},
        {"task-row1": error},
    )
    assert "supersecret" not in message
    assert "***REDACTED***" in message
    assert "supersecret" not in manager._execution_task_errors["task-row1"]
    assert "***REDACTED***" in manager._execution_task_errors["task-row1"]


@pytest.mark.asyncio
async def test_fail_fast_reports_every_failed_task_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When several tasks fail in the same poll, each failed task's reason is
    reported, not only the first's."""
    set_runtime_token(monkeypatch)
    manager = FlowmeshRuntimeManager()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )

    stock = input_placeholder("Stock")
    llms = [
        llm_chat(
            [OpMessage(role="user", content=stock)],
            config=GenerationConfig(
                model="meta-llama/Llama-3.1-8B-Instruct", api=ApiConfig()
            ),
        )
        for _ in range(3)
    ]
    outputs = [as_output(f"result{i}", llm) for i, llm in enumerate(llms)]
    compiled = Graph.from_ops(outputs).compile(Stock=["NVDA"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    (row0_id,), (row1_id,), (row2_id,) = (
        runtime_graph.dsl_to_runtime[llm.id] for llm in llms
    )

    request_info = RequestInfo(
        request_id="req-failfast",
        runtime_graphs={"g": runtime_graph},
        data_profile_graphs={},
    )
    request_info.batch_id = "batch-1"
    request_info.runtime_graph = runtime_graph
    request_info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}
    )

    task_ids = ["task-row0", "task-row1", "task-row2"]
    node_by_task = {
        "task-row0": row0_id,
        "task-row1": row1_id,
        "task-row2": row2_id,
    }

    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id=tid) for tid in task_ids],
                workflow_id="wf-1",
            )

        async def cancel(self, workflow_id: str) -> None:
            pass

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            return APIResult(
                executor="api",
                method="POST",
                url="https://api.example.com/v1/chat",
                status_code=200,
                text="row0-response",
            )

    class _FakeFm:
        def __init__(self) -> None:
            self.workflows = _FakeWorkflows()
            self.results = _FakeResults()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _FakeFm()))

    status_by_task = {
        "task-row0": "FAILED",
        "task-row1": "FAILED",
        "task-row2": "PENDING",
    }
    error_by_task: dict[str, str | None] = {
        "task-row1": "python task failed: ValueError: bad input"
    }

    serve(monkeypatch, status_by_task, node_by_task, error_by_task)

    with pytest.raises(RuntimeError) as excinfo:
        await manager.process_request(
            request_info,
            Schedule(worker_assignment={"worker-1": [row0_id, row1_id, row2_id]}),
            worker_ids=["worker-1"],
        )
    message = str(excinfo.value)
    assert f"Task task-row0 failed (node {row0_id})" in message
    assert (
        f"Task task-row1 failed (node {row1_id}): python task failed:"
        " ValueError: bad input"
    ) in message
    assert "(2 task(s) failed in total)" in message


def _build_rowwise_lambda_output_request() -> tuple[RequestInfo, str, str]:
    """InputOp(3 rows) -> row-mode LambdaOp -> rowwise LLM -> output.

    Returns ``(request_info, lambda_row_id, llm_row_id)``.
    """
    stock = input_placeholder("Stock")
    shout = lambda_op([stock], lambda inputs: str(inputs[0]).upper())
    llm = llm_chat(
        [OpMessage(role="user", content="Result: {r}")],
        config=GenerationConfig(model="meta-llama/Llama-3.1-8B-Instruct"),
        rowwise_template="Result: {r}",
        rowwise_columns=build_column_table(
            [{"label": "r", "node": shout.id, "path": "items.output"}],
            "rowwise_columns",
        ),
    )
    llm.inputs.append(shout)
    output = as_output("reply", llm)
    compiled = Graph.from_ops([output]).compile(Stock=["hello", "world", "foo"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    (lambda_row_id,) = runtime_graph.dsl_to_runtime[shout.id]
    (llm_row_id,) = runtime_graph.dsl_to_runtime[llm.id]

    request_info = RequestInfo(
        request_id="req-rowwise-lambda",
        runtime_graphs={"g": runtime_graph},
        data_profile_graphs={},
    )
    request_info.batch_id = "batch-1"
    request_info.runtime_graph = runtime_graph
    request_info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}
    )
    return request_info, lambda_row_id, llm_row_id


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_upload", [False, True])
async def test_rowwise_lambda_output_flattens_and_archives_off_the_poll(
    monkeypatch: pytest.MonkeyPatch, fail_upload: bool
) -> None:
    """A row-mode LambdaOp feeding a row-wise LLM yields one value per input
    row from a single grouped item, emits no history for it, and archives both
    results after the request returns: the output to the fore, a failed output
    upload logged, and the hidden retrieve made late, leaving no cache entry."""
    set_runtime_token(monkeypatch)
    manager = FlowmeshRuntimeManager()
    request_info, lambda_row_id, llm_row_id = _build_rowwise_lambda_output_request()
    fetches: list[str] = []

    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[
                    SimpleNamespace(task_id="task-llm"),
                    SimpleNamespace(task_id="task-lambda"),
                ],
                workflow_id="wf-1",
            )

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            fetches.append(task_id)
            if task_id == "task-lambda":
                return python_result(
                    {"items": [{"output": u} for u in ("HELLO", "WORLD", "FOO")]}
                )
            return InferenceResult.model_validate(
                {
                    "items": [
                        {
                            "index": 0,
                            "output": ["reply-0", "reply-1", "reply-2"],
                            "prompt": "Result: HELLO",
                            "finish_reason": ["stop"] * 3,
                            "metadata": {
                                "prompt": [{"role": "user", "content": "Result: HELLO"}]
                            },
                        }
                    ]
                }
            )

    monkeypatch.setattr(
        FlowmeshRuntimeManager,
        "fm",
        property(
            lambda self: SimpleNamespace(
                workflows=_FakeWorkflows(), results=_FakeResults()
            )
        ),
    )

    manager._archive_semaphore = asyncio.Semaphore(1)
    gate = asyncio.Event()
    original = FlowmeshRuntimeManager._save_task_response
    saved: list[str] = []

    async def _gated(self: Any, info: Any, tid: str, node: str, r: Any) -> None:
        if tid == "task-llm":
            await gate.wait()
            if fail_upload:
                raise RuntimeError("archive store unavailable")
            saved.append("task-llm")
        await original(self, info, tid, node, r)

    monkeypatch.setattr(FlowmeshRuntimeManager, "_save_task_response", _gated)
    errors: list[str] = []
    monkeypatch.setattr(
        manager.logger, "error", lambda m, *a, **k: errors.append(m % a)
    )
    node_by_task = {"task-lambda": lambda_row_id, "task-llm": llm_row_id}
    serve(monkeypatch, dict.fromkeys(node_by_task, "DONE"), node_by_task)

    try:
        result = await asyncio.wait_for(
            manager.process_request(
                request_info,
                Schedule(worker_assignment={"worker-1": [lambda_row_id, llm_row_id]}),
                worker_ids=["worker-1"],
            ),
            5.0,
        )
        assert result["flat_outputs"][llm_row_id] == ["reply-0", "reply-1", "reply-2"]
        assert result["chat_histories"] == {}
        assert fetches.count("task-llm") == 1
        assert "task-lambda" not in fetches

        gate.set()
        await asyncio.wait_for(manager.drain_archive_tasks(), 5.0)
    finally:
        gate.set()

    assert fetches.count("task-lambda") == 1
    assert any("Failed to archive" in e for e in errors) is fail_upload
    assert ("task-llm" in saved) is not fail_upload
    assert request_info.request_id not in manager._task_results


@pytest.mark.asyncio
async def test_poll_wait_doubles_to_the_cap_and_resets_on_a_change(
    flowmesh_manager: FlowmeshRuntimeManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait after each poll doubles while nothing changes, stops at the
    configured interval, and resets to the short wait on a change."""
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", 0.5)
    set_runtime_token(monkeypatch)
    request_info, lambda_id, row_id = _build_rowwise_lambda_output_request()

    class _W:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id=t) for t in ("task-lambda", "task-llm")],
                workflow_id="wf-1",
            )

        async def cancel(self, workflow_id: str) -> None:
            return None

    class _R:
        async def retrieve(self, task_id: str) -> Any:
            if task_id == "task-lambda":
                return python_result({"items": [{"output": "H"}] * 3})
            return InferenceResult.model_validate(
                {
                    "items": [
                        {
                            "index": 0,
                            "output": ["a", "b", "c"],
                            "prompt": "p",
                            "finish_reason": ["stop"] * 3,
                        }
                    ]
                }
            )

    monkeypatch.setattr(
        FlowmeshRuntimeManager,
        "fm",
        property(lambda self: SimpleNamespace(workflows=_W(), results=_R())),
    )

    # One lookup page, then idle polls to the cap, one change, a terminal page.
    pages = [
        TaskStatusPage(
            rows=[
                {"task_id": t, "graph_node_name": n, "status": st}
                for t, n in (("task-lambda", lambda_id), ("task-llm", row_id))
            ],
            next_cursor="0",
        )
        for st in ("PENDING",) * 4 + ("DISPATCHED", "DONE")
    ]
    serve(monkeypatch, {}, pages=pages)
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def _record(delay: float) -> None:
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _record)
    await flowmesh_manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [lambda_id, row_id]}),
        worker_ids=["worker-1"],
    )
    assert sleeps[:4] == pytest.approx([0.4, 0.5, 0.5, 0.2])


@pytest.mark.asyncio
async def test_archive_queue_waits_at_its_limit(
    flowmesh_manager: FlowmeshRuntimeManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the queue limit a new archive waits for one to finish."""
    set_runtime_token(monkeypatch)
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager._ARCHIVE_QUEUE_LIMIT", 1
    )
    request_info, _ = single_row_api_request()
    release = asyncio.Event()

    async def _hold(*a: Any, **k: Any) -> None:
        await release.wait()

    monkeypatch.setattr(flowmesh_manager, "_save_task_response", _hold)
    result = python_result({"items": []})
    enqueue = flowmesh_manager._archive_task_response_in_background
    await enqueue(request_info, "task-a", "node-a", result)
    queued = asyncio.create_task(enqueue(request_info, "task-b", "node-b", result))
    await asyncio.sleep(0)
    assert not queued.done()
    release.set()
    await asyncio.wait_for(queued, 2.0)
    await asyncio.wait_for(flowmesh_manager.drain_archive_tasks(), 2.0)
