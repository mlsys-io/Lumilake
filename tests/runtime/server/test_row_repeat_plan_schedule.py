"""Row-repeat plans survive scheduling: cache key, template hash, placement, guards."""

import dataclasses
import json
from typing import Any, cast

import pytest

from lumilake import envs
from lumilake_hook import GpuDevice, WorkerGpu, WorkerProfile
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime.job_manager.base import BatchSelection
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import LumilakeRequestConfig
from lumilake_server.runtime.row_placement import (
    RowPlacementError,
    graph_requires_gpu,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from lumilake_server.runtime.server import LumilakeServer
from tests.support.runtime_server import (
    RecordingRuntimeManager,
    attach_request_states,
    make_batch,
    make_workflow,
)
from tests.support.workflows import compile_yaml

_FUNCTIONS = {
    "row": "def row(inputs):\n    return inputs",
    "profile_prompt": "def profile_prompt(inputs):\n    return inputs",
    "profile_decide": "def profile_decide(inputs):\n    return inputs",
}


def _row_yaml(
    *,
    until: str = "accepted",
    deadlines: list[int] | None = None,
    accepted_from: str | None = None,
) -> dict[str, Any]:
    decide_inputs = ["$in", "Prompt"]
    if accepted_from is not None:
        decide_inputs.append(accepted_from)
    return {
        "name": "rows",
        "inputs": {"Touched": ["a", "b"], "TopicStrings": ["t"]},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": until,
                "max_iter": 10,
                "attempt_seconds": deadlines or [40, 80],
                "output": "Step",
                "body": [
                    {
                        "id": "Prompt",
                        "op": "LambdaOp",
                        "inputs": ["$in", "TopicStrings"],
                        "mode": "list",
                        "fn_name": "profile_prompt",
                        "uses": ["row"],
                    },
                    {
                        "id": "Step",
                        "op": "LambdaOp",
                        "inputs": decide_inputs,
                        "mode": "list",
                        "fn_name": "profile_decide",
                        "uses": ["row"],
                    },
                ],
            },
            {
                "id": "Endpoints",
                "op": "LambdaOp",
                "inputs": ["Updated"],
                "mode": "list",
                "fn_name": "row",
                "uses": ["row"],
            },
        ],
        "outputs": [{"name": "result", "ref": "Endpoints"}],
    }


def _row_graph_count(rows: int, max_iter: int = 10) -> dict[str, Any]:
    document = _row_yaml()
    document["inputs"]["Touched"] = [f"r{i}" for i in range(rows)]
    document["ops"][0]["max_iter"] = max_iter
    return document


def _plan_of(document: dict[str, Any]):
    parsed = next(iter(parse_yaml_payload(document).values()))
    compiled = compile_yaml(document)
    runtime_graph = RuntimeGraphBuilder().build(compiled, node_prefix="rows")
    return (
        parsed,
        compiled,
        runtime_graph,
        next(iter(runtime_graph.row_repeats.values())),
    )


def test_the_plan_round_trips_through_graph_and_runtime_serialization() -> None:
    parsed, compiled, runtime_graph, plan = _plan_of(_row_yaml())
    assert list(parsed.row_repeats) == [plan.plan_id]
    assert parsed.row_repeats[plan.plan_id].steps == plan.steps
    compiled_payload = compiled.serialize()
    assert "row_repeats" in compiled_payload
    restored_compiled = json.loads(json.dumps(compiled_payload))
    assert restored_compiled["row_repeats"][plan.plan_id]["attempt_seconds"] == [
        40.0,
        80.0,
    ]
    runtime_payload = json.loads(json.dumps(runtime_graph.serialize()))
    restored_runtime = RuntimeGraph.model_validate(runtime_payload)
    assert set(restored_runtime.row_repeats) == {plan.plan_id}
    restored_plan = restored_runtime.row_repeats[plan.plan_id]
    assert restored_plan.max_iter == plan.max_iter
    assert restored_plan.until == plan.until
    assert restored_plan.gather_id == plan.gather_id
    assert restored_plan.input_id == plan.input_id


def test_preview_template_hash_changes_with_deadlines_or_stop_field() -> None:
    base = compile_yaml(_row_yaml()).template_payload()
    deadlines = compile_yaml(_row_yaml(deadlines=[40, 160])).template_payload()
    stop = compile_yaml(_row_yaml(until="confirmed")).template_payload()
    assert base != deadlines
    assert base != stop
    assert deadlines != stop


def test_one_template_and_one_schedule_for_any_row_count_and_million_bounds() -> None:
    shapes = [
        _row_graph_count(1),
        _row_graph_count(2_000),
        _row_graph_count(2, max_iter=1_000_000),
        _row_graph_count(3, max_iter=5_000_000),
    ]
    node_counts = set()
    for document in shapes:
        _, compiled, runtime_graph, plan = _plan_of(document)
        node_counts.add(len(runtime_graph.nodes))
        assert len(compiled.row_repeats) == 1
        assert len(runtime_graph.row_repeats) == 1
        assert plan.max_iter == document["ops"][0]["max_iter"]
        assert all(step.step_id not in runtime_graph.nodes for step in plan.steps)
        assert plan.gather_id in runtime_graph.nodes
    assert node_counts == {2}


def test_the_plan_cache_key_changes_with_deadlines_or_stop_field(
    server_factory,
) -> None:
    server = server_factory()
    hashes = []
    for document in (
        _row_yaml(),
        _row_yaml(deadlines=[40, 160]),
        _row_yaml(until="confirmed"),
    ):
        template_hash = compile_yaml(document).template_payload()
        item = make_workflow(
            workflow_id="wf-1",
            request_id="req-1",
            graph_name="rows",
            public_graph_name="rows",
            template_hash=json.dumps(template_hash, sort_keys=True),
        )
        hashes.append(server._build_plan_cache_key(["worker-1"], {"parent": [item]}))
    assert len(set(hashes)) == 3
    same = [
        server._build_plan_cache_key(["worker-1"], {"parent": [item]})
        for item in (
            make_workflow(
                workflow_id="wf-1",
                request_id="req-1",
                graph_name="rows",
                public_graph_name="rows",
                template_hash=json.dumps(
                    compile_yaml(_row_yaml()).template_payload(), sort_keys=True
                ),
            ),
        )
    ]
    assert same[0] == hashes[0]


def _gpu_profile(utilization: float = 0.9) -> WorkerProfile:
    return WorkerProfile(
        supported_task_types=frozenset({"inference", "python"}),
        gpu=WorkerGpu(
            devices=(GpuDevice(name="H200", memory_total_bytes=140 * 1024**3),)
        ),
        gpu_memory_fraction=utilization,
    )


@pytest.mark.asyncio
async def test_schedule_count_is_one_for_1_and_2000_rows_and_placement_binds_once(
    server_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schedule_calls: list[int] = []

    for rows in (1, 2_000):
        calls_before = len(schedule_calls)
        server = server_factory()
        runtime_manager = RecordingRuntimeManager()
        server.runtime_manager = cast(Any, runtime_manager)
        compiled = compile_yaml(_row_graph_count(rows))
        runtime_graph = RuntimeGraphBuilder().build(compiled, node_prefix="rows")
        workflow = make_workflow(
            workflow_id=f"wf-{rows}",
            request_id="req-rows",
            graph_name="rows",
            public_graph_name="rows",
            template_hash=json.dumps(compiled.template_payload(), sort_keys=True),
        )
        workflow = dataclasses.replace(
            workflow,
            runtime_graph=runtime_graph,
            dsl_graph=compiled,
        )
        attach_request_states(server, [workflow])
        server._requests["req-rows"].batch_node_counts["batch-1"] = {
            "raw": len(runtime_graph.nodes),
            "optimized": 0,
        }
        batch = make_batch([workflow])
        server._runtime_builder = _FixedBuilder(runtime_graph)

        async def _fake_schedule(**kwargs: Any) -> Schedule:
            schedule_calls.append(rows)
            nodes = list(kwargs["runtime_graph"].nodes)
            return Schedule(worker_assignment={"worker-1": nodes})

        monkeypatch.setattr(envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
        monkeypatch.setattr(server, "_generate_schedule_in_subprocess", _fake_schedule)
        gather = _FakeGatherRunner()
        monkeypatch.setattr(server, "_row_gather_runner", lambda *a, **k: gather)
        await server._process_batch(
            batch,
            "batch-1",
            ["worker-1"],
            {"worker-1": WorkerProfile(supported_task_types=frozenset({"python"}))},
            execution_request_id="exec-1",
            member_request_ids={"req-rows"},
        )
        assert len(schedule_calls) == calls_before + 1
        assert schedule_calls[-1] == rows
        assert server._requests["req-rows"].plan_cache
        assert len(gather.calls) == 1


class _FakeGatherRunner:
    """Records each gather's rows and invariants; commits accepted rows."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def before_cut(self, worker_ids: frozenset[str]) -> None:
        return None

    async def run_gather(
        self,
        plan: Any,
        rows: Any,
        invariants: Any,
        request_info: Any,
    ) -> Any:
        from lumilake_server.runtime.row_gather import GatherOutcome
        from lumilake_server.runtime.row_steps import StepUsage

        self.calls.append(
            {
                "plan_id": plan.plan_id,
                "rows": list(rows),
                "invariants": {k: list(v) for k, v in invariants.items()},
            }
        )
        return GatherOutcome(
            rows=list(rows),
            usage=StepUsage(prompt_tokens=len(rows), completion_tokens=1),
            issued_steps=len(rows),
            settled_steps=len(rows),
        )

    async def close(self) -> None:
        return None


class _FixedBuilder:
    """Return one already-built runtime graph whatever the compiled input."""

    def __init__(self, runtime_graph: RuntimeGraph) -> None:
        self._runtime_graph = runtime_graph

    def build(
        self,
        compiled_graph: Any,
        task_type_override: str | None = None,
        node_prefix: str | None = None,
    ) -> RuntimeGraph:
        if task_type_override == "data_profile":
            return RuntimeGraph(nodes={}, node_order=[], output_node_map={})
        return self._runtime_graph


def _chat_body_row_yaml() -> dict[str, Any]:
    document = _row_yaml()
    document["ops"][0]["body"] = [
        {
            "id": "Prompt",
            "op": "LambdaOp",
            "inputs": ["$in", "TopicStrings"],
            "mode": "list",
            "fn_name": "profile_prompt",
            "uses": ["row"],
        },
        {
            "id": "Chat",
            "op": "LLMChatOp",
            "inputs": ["Prompt"],
            "rowwise_template": "prompt",
            "rowwise_columns": [{"label": "p", "node": "Prompt"}],
            "messages": [{"role": "user", "content": "{p}"}],
            "config": {"model": "model-a", "gpu_memory_utilization": 0.5},
        },
        {
            "id": "Step",
            "op": "LambdaOp",
            "inputs": ["$in", "Chat"],
            "mode": "list",
            "fn_name": "profile_decide",
            "uses": ["row"],
        },
    ]
    return document


def test_requires_gpu_names_the_private_step_of_a_gpu_repeat_body() -> None:
    from lumilake_server.routes.jobs import _gpu_node_ids

    class _Server:
        _runtime_builder = RuntimeGraphBuilder()

        @staticmethod
        def parse_query(graph_specs: dict[str, Any]) -> dict[str, Any]:
            return {
                name: compile_yaml(document) for name, document in graph_specs.items()
            }

    compiled = compile_yaml(_chat_body_row_yaml())
    graph = RuntimeGraphBuilder().build(compiled, node_prefix="rows")
    plan = next(iter(graph.row_repeats.values()))
    step = next(step for step in plan.steps if step.authored_id == "Chat")
    node_ids = _gpu_node_ids(cast(Any, _Server()), {"rows": compiled})
    assert node_ids == [step.step_id]
    python_only = compile_yaml(_row_yaml())
    assert _gpu_node_ids(cast(Any, _Server()), {"rows": python_only}) == []


def test_a_gpu_repeat_body_is_reported_as_requiring_a_gpu() -> None:
    compiled = compile_yaml(_chat_body_row_yaml())
    runtime_graph = RuntimeGraphBuilder().build(compiled, node_prefix="rows")
    assert graph_requires_gpu(runtime_graph)
    assert LumilakeServer._batch_requires_gpu(_batch_with(runtime_graph))
    python_only = RuntimeGraphBuilder().build(
        compile_yaml(_row_yaml()), node_prefix="rows"
    )
    assert not graph_requires_gpu(python_only)
    assert not LumilakeServer._batch_requires_gpu(_batch_with(python_only))


def _batch_with(graph: RuntimeGraph) -> BatchSelection:
    return BatchSelection(
        workflows=[],
        runtime_graphs={"rows": graph},
        data_profile_graphs={"rows": graph},
        config=LumilakeRequestConfig(user_id="u", principal_id="u"),
    )


@pytest.mark.asyncio
async def test_process_batch_binds_placement_on_a_cache_hit(
    server_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = cast(Any, runtime_manager)
    compiled = compile_yaml(_chat_body_row_yaml())
    runtime_graph = RuntimeGraphBuilder().build(compiled, node_prefix="rows")
    workflow = dataclasses.replace(
        make_workflow(
            workflow_id="wf-1",
            request_id="req-rows",
            graph_name="rows",
            public_graph_name="rows",
            template_hash=json.dumps(compiled.template_payload(), sort_keys=True),
        ),
        runtime_graph=runtime_graph,
        dsl_graph=compiled,
    )
    attach_request_states(server, [workflow])
    state = server._requests["req-rows"]
    state.batch_node_counts["batch-1"] = {"raw": 0, "optimized": 0}
    state.batch_node_counts["batch-2"] = {"raw": 0, "optimized": 0}
    batch = make_batch([workflow])
    server._runtime_builder = _FixedBuilder(runtime_graph)

    profiles = {
        "gpu-1": _gpu_profile(0.9),
        "cpu-1": WorkerProfile(
            supported_task_types=frozenset({"python"}),
            cpu_cores=8,
            memory_total_bytes=32 * 1024**3,
        ),
    }
    schedule_calls: list[int] = []

    async def _fake_schedule(**kwargs: Any) -> Schedule:
        schedule_calls.append(1)
        return Schedule(
            worker_assignment={
                "cpu-1": [node for node in runtime_graph.nodes if "gather" in node],
                "gpu-1": [node for node in runtime_graph.nodes if "gather" not in node],
            }
        )

    seen: list[dict[str, Any]] = []

    def _capture_gather_runner(request_info: Any, journal: Any) -> _FakeGatherRunner:
        seen.append(dict(request_info.row_placements))
        return _FakeGatherRunner()

    monkeypatch.setattr(envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
    monkeypatch.setattr(server, "_generate_schedule_in_subprocess", _fake_schedule)
    monkeypatch.setattr(server, "_row_gather_runner", _capture_gather_runner)
    await server._process_batch(
        batch,
        "batch-1",
        ["gpu-1", "cpu-1"],
        profiles,
        execution_request_id="exec-1",
        member_request_ids={"req-rows"},
    )
    await server._process_batch(
        batch,
        "batch-2",
        ["gpu-1", "cpu-1"],
        profiles,
        execution_request_id="exec-1",
        member_request_ids={"req-rows"},
    )
    assert len(schedule_calls) == 1
    assert len(seen) == 2
    plan = next(iter(runtime_graph.row_repeats.values()))
    (merged_plan_id,) = [
        plan_id for plan_id in seen[0] if plan_id.endswith(f"::{plan.plan_id}")
    ]
    placement = seen[0][merged_plan_id]
    assert seen[1] == seen[0]
    assert set(placement.step_workers) == {step.step_id for step in plan.steps}
    chat = next(step for step in plan.steps if step.authored_id == "Chat")
    assert placement.step_workers[chat.step_id] == "gpu-1"
    prompt = next(step for step in plan.steps if step.authored_id == "Prompt")
    assert placement.step_workers[prompt.step_id] == "cpu-1"


@pytest.mark.asyncio
async def test_process_batch_refuses_when_no_gpu_worker_matches_the_body_model(
    server_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = server_factory()
    server.runtime_manager = cast(Any, RecordingRuntimeManager())
    compiled = compile_yaml(_chat_body_row_yaml())
    runtime_graph = RuntimeGraphBuilder().build(compiled, node_prefix="rows")
    workflow = dataclasses.replace(
        make_workflow(
            workflow_id="wf-1",
            request_id="req-rows",
            graph_name="rows",
            public_graph_name="rows",
            template_hash=json.dumps(compiled.template_payload(), sort_keys=True),
        ),
        runtime_graph=runtime_graph,
        dsl_graph=compiled,
    )
    attach_request_states(server, [workflow])
    server._requests["req-rows"].batch_node_counts["batch-1"] = {
        "raw": 0,
        "optimized": 0,
    }
    batch = make_batch([workflow])
    server._runtime_builder = _FixedBuilder(runtime_graph)

    async def _fake_schedule(**kwargs: Any) -> Schedule:
        return Schedule(worker_assignment={"cpu-1": list(runtime_graph.nodes)})

    monkeypatch.setattr(envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
    monkeypatch.setattr(server, "_generate_schedule_in_subprocess", _fake_schedule)
    with pytest.raises(RowPlacementError, match="row repeat 'Updated' step 'Chat'"):
        await server._process_batch(
            batch,
            "batch-1",
            ["cpu-1"],
            {
                "cpu-1": WorkerProfile(
                    supported_task_types=frozenset({"python"}),
                    cpu_cores=8,
                    memory_total_bytes=32 * 1024**3,
                )
            },
            execution_request_id="exec-1",
            member_request_ids={"req-rows"},
        )


def _four_stage_row_yaml() -> dict[str, Any]:
    stages: list[dict[str, Any]] = []
    previous = "Touched"
    body_step_fn = "profile_prompt"
    for index in range(4):
        stage_id = f"Stage{index}"
        barrier_id = f"Barrier{index}"
        stages.append(
            {
                "id": stage_id,
                "op": "RepeatOp",
                "input": previous,
                "key": "node_id",
                "until": "accepted",
                "max_iter": 1_000_000,
                "attempt_seconds": [40, 80],
                "output": f"Step{index}",
                "body": [
                    {
                        "id": f"Prompt{index}",
                        "op": "LambdaOp",
                        "inputs": ["$in", "TopicStrings"],
                        "mode": "list",
                        "fn_name": body_step_fn,
                        "uses": ["row"],
                    },
                    {
                        "id": f"Step{index}",
                        "op": "LambdaOp",
                        "inputs": ["$in", f"Prompt{index}", "TopicStrings"],
                        "mode": "list",
                        "fn_name": "profile_decide",
                        "uses": ["row"],
                    },
                ],
            }
        )
        if index < 3:
            stages.append(
                {
                    "id": barrier_id,
                    "op": "LambdaOp",
                    "inputs": [stage_id, "TopicStrings"],
                    "mode": "list",
                    "fn_name": "row",
                    "uses": ["row"],
                }
            )
            previous = barrier_id
        else:
            previous = stage_id
    stages.append(
        {
            "id": "Deliver",
            "op": "LambdaOp",
            "inputs": [previous],
            "mode": "list",
            "fn_name": "row",
            "uses": ["row"],
        }
    )
    document = _row_yaml()
    document["ops"] = stages
    document["outputs"] = [{"name": "result", "ref": "Deliver"}]
    return document


def test_four_repeated_stages_with_three_barriers_and_delivery_plan_once() -> None:
    compiled = compile_yaml(_four_stage_row_yaml())
    runtime_graph = RuntimeGraphBuilder().build(compiled, node_prefix="rows")
    assert len(compiled.row_repeats) == 4
    assert len(runtime_graph.row_repeats) == 4
    plan_ids = set(compiled.row_repeats)
    assert len(plan_ids) == 4
    assert sum(1 for node in runtime_graph.nodes if "gather_" in node) == 4
    assert sum(1 for node in runtime_graph.nodes if "Barrier" in node) == 3
    for plan in runtime_graph.row_repeats.values():
        assert plan.gather_id in runtime_graph.nodes
        assert len(plan.steps) == 2
    assert len(runtime_graph.nodes) == 8
    assert compiled.serialize()["row_repeats"].keys() == plan_ids
    assert compiled.template_payload()["row_repeats"].keys() == plan_ids
