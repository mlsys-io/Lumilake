"""Row-repeat batches route through RowExecution on cache hits and misses."""

import dataclasses
import json
from typing import Any, cast

import pytest

from lumilake import envs
from lumilake_hook import WorkerProfile
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.row_gather import GatherOutcome
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.runtime.row_steps import StepUsage
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from tests.runtime.server.test_row_repeat_plan_schedule import (
    _chat_body_row_yaml,
    _FixedBuilder,
    _gpu_profile,
    _row_yaml,
)
from tests.support.runtime_server import (
    RecordingRuntimeManager,
    attach_request_states,
    make_batch,
    make_workflow,
)
from tests.support.workflows import compile_yaml


class _RecordingGather:
    """Gather runner that records calls and returns the rows as committed."""

    def __init__(self, usage: StepUsage | None = None) -> None:
        self.usage = usage
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def before_cut(self, worker_ids: frozenset[str]) -> None:
        return None

    async def run_gather(
        self,
        plan: RowRepeatPlan,
        rows: Any,
        invariants: Any,
        request_info: Any,
    ) -> GatherOutcome:
        self.calls.append(
            {
                "plan_id": plan.plan_id,
                "rows": list(rows),
                "invariants": {k: list(v) for k, v in invariants.items()},
            }
        )
        usage = self.usage or StepUsage(prompt_tokens=len(rows), completion_tokens=1)
        return GatherOutcome(
            rows=list(rows),
            usage=usage,
            issued_steps=len(rows),
            settled_steps=len(rows),
        )

    async def close(self) -> None:
        self.closed = True


def _ancestor_row_yaml() -> dict[str, Any]:
    document = _row_yaml()
    document["ops"].insert(
        0,
        {
            "id": "Prepared",
            "op": "LambdaOp",
            "inputs": ["Touched"],
            "mode": "list",
            "fn_name": "row",
            "uses": ["row"],
        },
    )
    document["ops"][1]["input"] = "Prepared"
    return document


def _plan_suffix(plan_id: str, authored: str) -> bool:
    return plan_id.endswith(f"::{authored}")


def _setup(
    server: Any,
    document: dict[str, Any],
    request_id: str,
) -> tuple[RuntimeGraph, Any]:
    runtime_graph = RuntimeGraphBuilder().build(
        compile_yaml(document), node_prefix="rows"
    )
    workflow = dataclasses.replace(
        make_workflow(
            workflow_id="wf-1",
            request_id=request_id,
            graph_name="rows",
            public_graph_name="rows",
            template_hash=json.dumps(
                compile_yaml(document).template_payload(), sort_keys=True
            ),
        ),
        runtime_graph=runtime_graph,
        dsl_graph=compile_yaml(document),
    )
    attach_request_states(server, [workflow])
    server._requests[request_id].batch_node_counts["batch-1"] = {
        "raw": 0,
        "optimized": 0,
    }
    server._runtime_builder = _FixedBuilder(runtime_graph)
    return runtime_graph, workflow


@pytest.mark.asyncio
async def test_process_batch_runs_segments_through_row_execution(
    server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = cast(Any, runtime_manager)
    graph, workflow = _setup(server, _ancestor_row_yaml(), "req-rows")
    segments: list[tuple[str, list[str]]] = []

    async def _process_request(
        request_info: Any, schedule: Schedule, worker_ids: list[str]
    ) -> dict[str, Any]:
        segments.append(
            (request_info.batch_id, list(request_info.runtime_graph.node_order))
        )
        outputs = {
            node_id: (
                [json.dumps(["a", "b"])]
                if request_info.batch_id == "batch-1:rowcut0"
                else ["[]"]
            )
            for node_id in request_info.runtime_graph.node_order
        }
        return {"flat_outputs": outputs, "chat_histories": {}, "task_node_map": {}}

    async def _fake_schedule(**kwargs: Any) -> Schedule:
        return Schedule(worker_assignment={"worker-1": list(graph.nodes)})

    gather = _RecordingGather()
    monkeypatch.setattr(envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
    monkeypatch.setattr(server, "_generate_schedule_in_subprocess", _fake_schedule)
    monkeypatch.setattr(server, "_row_gather_runner", lambda *a, **k: gather)
    monkeypatch.setattr(runtime_manager, "process_request", _process_request)
    batch = make_batch([workflow])
    outputs, _ = await server._process_batch(
        batch,
        "batch-1",
        ["worker-1"],
        {"worker-1": WorkerProfile(supported_task_types=frozenset({"python"}))},
        execution_request_id="exec-1",
        member_request_ids={"req-rows"},
    )
    # The ancestor cut runs before the gather and delivery runs after it.
    assert [batch_id for batch_id, _ in segments] == [
        "batch-1:rowcut0",
        "batch-1:rowcut1",
    ]
    assert len(segments[0][1]) == 1
    assert "Prepared" in segments[0][1][0]
    assert segments[1][1] == ["rows_bc51e9e6__lambda_rows_Endpoints_9420"]
    assert len(gather.calls) == 1
    assert _plan_suffix(gather.calls[0]["plan_id"], "repeat_rows_Updated_6449")
    assert gather.calls[0]["rows"] == ["a", "b"]
    assert gather.calls[0]["invariants"] == {"TopicStrings": ["t"]}
    assert gather.closed
    assert set(outputs["wf-1"]) == {"result"}


@pytest.mark.asyncio
async def test_process_batch_refuses_an_empty_row_input_without_work(
    server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = cast(Any, runtime_manager)
    document = _row_yaml()
    document["inputs"]["Touched"] = []
    graph, workflow = _setup(server, document, "req-rows")
    segments: list[str] = []

    async def _process_request(
        request_info: Any, schedule: Schedule, worker_ids: list[str]
    ) -> dict[str, Any]:
        segments.append(request_info.batch_id)
        return {"flat_outputs": {}, "chat_histories": {}, "task_node_map": {}}

    async def _fake_schedule(**kwargs: Any) -> Schedule:
        return Schedule(worker_assignment={"worker-1": list(graph.nodes)})

    gather = _RecordingGather()
    monkeypatch.setattr(envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
    monkeypatch.setattr(server, "_generate_schedule_in_subprocess", _fake_schedule)
    monkeypatch.setattr(server, "_row_gather_runner", lambda *a, **k: gather)
    monkeypatch.setattr(runtime_manager, "process_request", _process_request)
    await server._process_batch(
        make_batch([workflow]),
        "batch-1",
        ["worker-1"],
        {"worker-1": WorkerProfile(supported_task_types=frozenset({"python"}))},
        execution_request_id="exec-1",
        member_request_ids={"req-rows"},
    )
    assert len(gather.calls) == 1
    assert _plan_suffix(gather.calls[0]["plan_id"], "repeat_rows_Updated_6449")
    assert gather.calls[0]["rows"] == []
    assert gather.calls[0]["invariants"] == {"TopicStrings": ["t"]}
    assert segments == ["batch-1:rowcut1"]


@pytest.mark.asyncio
async def test_process_batch_adds_row_chat_usage_once_per_request(
    server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = cast(Any, runtime_manager)
    graph, workflow = _setup(server, _chat_body_row_yaml(), "req-rows")

    async def _process_request(
        request_info: Any, schedule: Schedule, worker_ids: list[str]
    ) -> dict[str, Any]:
        return {"flat_outputs": {}, "chat_histories": {}, "task_node_map": {}}

    async def _fake_schedule(**kwargs: Any) -> Schedule:
        return Schedule(
            worker_assignment={
                "cpu-1": [n for n in graph.nodes if "gather" in n],
                "gpu-1": [n for n in graph.nodes if "gather" not in n],
            }
        )

    gather = _RecordingGather(usage=StepUsage(prompt_tokens=7, completion_tokens=3))
    monkeypatch.setattr(envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
    monkeypatch.setattr(server, "_generate_schedule_in_subprocess", _fake_schedule)
    monkeypatch.setattr(server, "_row_gather_runner", lambda *a, **k: gather)
    monkeypatch.setattr(runtime_manager, "process_request", _process_request)
    profiles = {
        "gpu-1": _gpu_profile(0.9),
        "cpu-1": WorkerProfile(supported_task_types=frozenset({"python"})),
    }
    await server._process_batch(
        make_batch([workflow]),
        "batch-1",
        ["gpu-1", "cpu-1"],
        profiles,
        execution_request_id="exec-1",
        member_request_ids={"req-rows"},
    )
    state = server._requests["req-rows"]
    assert state.row_chat_prompt_tokens == 7
    assert state.row_chat_completion_tokens == 3


@pytest.mark.asyncio
async def test_process_batch_fails_and_closes_services_when_a_gather_fails(
    server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = cast(Any, runtime_manager)
    graph, workflow = _setup(server, _row_yaml(), "req-rows")

    async def _process_request(
        request_info: Any, schedule: Schedule, worker_ids: list[str]
    ) -> dict[str, Any]:
        return {"flat_outputs": {}, "chat_histories": {}, "task_node_map": {}}

    async def _fake_schedule(**kwargs: Any) -> Schedule:
        return Schedule(worker_assignment={"worker-1": list(graph.nodes)})

    class _FailingGather(_RecordingGather):
        async def run_gather(self, *args: Any, **kwargs: Any) -> GatherOutcome:
            raise RuntimeError("gather failed")

    gather = _FailingGather()
    monkeypatch.setattr(envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
    monkeypatch.setattr(server, "_generate_schedule_in_subprocess", _fake_schedule)
    monkeypatch.setattr(server, "_row_gather_runner", lambda *a, **k: gather)
    monkeypatch.setattr(runtime_manager, "process_request", _process_request)
    with pytest.raises(Exception, match="gather failed"):
        await server._process_batch(
            make_batch([workflow]),
            "batch-1",
            ["worker-1"],
            {"worker-1": WorkerProfile(supported_task_types=frozenset({"python"}))},
            execution_request_id="exec-1",
            member_request_ids={"req-rows"},
        )
    assert gather.closed
