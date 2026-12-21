"""RowPlacement: one compatible GPU worker and one CPU sandbox per plan."""

from typing import Any

import pytest

from lumilake_hook import GpuDevice, WorkerGpu, WorkerProfile
from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.protocol import HardwareRequirements
from lumilake_server.runtime.row_placement import (
    ROW_IPC_CONTAINER_ROOT,
    ROW_IPC_HOST_ROOT,
    RowPlacementError,
    compute_row_placements,
    plan_worker,
    python_placement,
)
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan, plan_from_repeat

_FUNCTIONS = {
    "prompt": "def prompt(items):\n    return items[0]",
    "decide": "def decide(items):\n    return items[0]",
}

_MODEL = "Qwen/Qwen3.8-27B-FP8"


def _document(body: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "name": "t",
        "inputs": {"Touched": [], "Topics": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 16,
                "attempt_seconds": [40, 80],
                "output": body[-1]["id"],
                "body": body,
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }


def _chat_step() -> dict[str, Any]:
    return {
        "id": "Reply",
        "op": "LLMChatOp",
        "inputs": ["ReplyPrompt"],
        "prompt": {"template": "Answer"},
        "config": {"model": _MODEL, "max_tokens": 128, "gpu_memory_utilization": 0.5},
    }


def _prompt_step() -> dict[str, Any]:
    return {
        "id": "ReplyPrompt",
        "op": "LambdaOp",
        "inputs": ["$in", "Topics"],
        "mode": "list",
        "fn_name": "prompt",
        "uses": ["prompt"],
    }


def _decide_step() -> dict[str, Any]:
    return {
        "id": "Decide",
        "op": "LambdaOp",
        "inputs": ["$in", "Reply", "Topics"],
        "mode": "list",
        "fn_name": "decide",
        "uses": ["decide"],
    }


def _plan(body: list[dict[str, Any]] | None = None) -> RowRepeatPlan:
    entries = body or [_prompt_step(), _decide_step()]
    workflow = read_workflow(_document(entries))
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    body_ids = {entry["id"] for entry in entries}
    invariants: dict[str, str] = {}
    for entry in entries:
        for ref in entry.get("inputs", []):
            if ref in body_ids or ref == "$in":
                continue
            invariants.setdefault(ref, f"inv_{ref}")
    return plan_from_repeat(
        repeat,
        plan_id="p1",
        input_id="input_node",
        gather_id="gather_node",
        invariant_nodes=invariants,
    )


def _cpu_profile(task_types: frozenset[str] | None = None) -> WorkerProfile:
    return WorkerProfile(
        supported_task_types=task_types or frozenset({"python"}),
        cpu_cores=8,
        memory_total_bytes=32 * 1024**3,
    )


def _gpu_profile(utilization: float = 0.9, model: str = _MODEL) -> WorkerProfile:
    return WorkerProfile(
        supported_task_types=frozenset({"inference", "python"}),
        gpu=WorkerGpu(
            devices=(GpuDevice(name="H200", memory_total_bytes=140 * 1024**3),)
        ),
        gpu_memory_fraction=utilization,
    )


def test_placement_binds_python_steps_to_one_cpu_and_chat_to_one_gpu() -> None:
    plan = _plan([_prompt_step(), _chat_step(), _decide_step()])
    profiles = {
        "gpu-1": _gpu_profile(),
        "cpu-1": _cpu_profile(),
        "cpu-2": _cpu_profile(),
    }
    placements = compute_row_placements(
        {plan.plan_id: plan}, ["gpu-1", "cpu-1", "cpu-2"], profiles
    )
    placement = placements[plan.plan_id]
    assert set(placement.step_workers) == {step.step_id for step in plan.steps}
    by_authored = {
        step.authored_id: placement.step_workers[step.step_id] for step in plan.steps
    }
    assert by_authored["ReplyPrompt"] == "cpu-1"
    assert by_authored["Decide"] == "cpu-1"
    assert by_authored["Reply"] == "gpu-1"
    assert plan_worker(placement, plan, gpu=False) == "cpu-1"
    assert plan_worker(placement, plan, gpu=True) == "gpu-1"
    py = python_placement(plan, placement)
    assert py is not None
    assert py.worker_id == "cpu-1"
    assert py.ipc_host_root == ROW_IPC_HOST_ROOT
    assert py.ipc_container_root == ROW_IPC_CONTAINER_ROOT


def test_placement_refuses_when_no_cpu_worker_is_eligible() -> None:
    plan = _plan()
    profiles = {
        "gpu-1": _gpu_profile(),
        "cpu-1": _cpu_profile(frozenset({"inference"})),
    }
    with pytest.raises(RowPlacementError, match="CPU worker"):
        compute_row_placements({plan.plan_id: plan}, ["gpu-1", "cpu-1"], profiles)


def test_placement_refuses_when_a_gpu_worker_cannot_hold_the_fraction() -> None:
    plan = _plan([_prompt_step(), _chat_step(), _decide_step()])
    profiles = {
        "gpu-1": _gpu_profile(utilization=0.25),
        "cpu-1": _cpu_profile(),
    }
    with pytest.raises(RowPlacementError, match="GPU worker"):
        compute_row_placements({plan.plan_id: plan}, ["gpu-1", "cpu-1"], profiles)


def test_placement_refuses_when_gpu_steps_need_two_workers() -> None:
    other = _chat_step()
    other["id"] = "ReplyOther"
    other["config"] = {
        "model": "other/model",
        "max_tokens": 128,
        "gpu_memory_utilization": 0.95,
    }
    decide = _decide_step()
    decide["inputs"] = ["$in", "ReplyOther", "Topics"]
    plan = _plan([_prompt_step(), _chat_step(), other, decide])
    profiles = {
        "gpu-1": _gpu_profile(utilization=0.6, model=_MODEL),
        "gpu-2": _gpu_profile(utilization=0.99, model="other/model"),
        "cpu-1": _cpu_profile(),
    }
    with pytest.raises(RowPlacementError, match="one compatible model placement"):
        compute_row_placements(
            {plan.plan_id: plan}, ["gpu-1", "gpu-2", "cpu-1"], profiles
        )


def test_placement_checks_the_cpu_session_memory_limit() -> None:
    plan = _plan()
    tight = WorkerProfile(
        supported_task_types=frozenset({"python"}),
        cpu_cores=8,
        memory_total_bytes=8 * 1024**3,
        max_session_memory_bytes=4 * 1024**3,
    )
    profiles = {"cpu-1": tight}
    with pytest.raises(RowPlacementError, match="CPU worker"):
        compute_row_placements(
            {plan.plan_id: plan},
            ["cpu-1"],
            profiles,
            hardware=HardwareRequirements(memory="8Gi"),
        )
    assert compute_row_placements(
        {plan.plan_id: plan},
        ["cpu-1"],
        {"cpu-1": tight},
        hardware=HardwareRequirements(memory="2Gi"),
    )[plan.plan_id].step_workers


def test_no_python_step_gives_no_python_placement() -> None:
    plan = _plan([_prompt_step(), _decide_step()])
    placements = compute_row_placements(
        {plan.plan_id: plan}, ["cpu-1"], {"cpu-1": _cpu_profile()}
    )
    assert plan_worker(placements[plan.plan_id], plan, gpu=True) is None


def test_placement_is_one_gpu_and_one_cpu_across_all_plans() -> None:
    first = _plan([_prompt_step(), _chat_step(), _decide_step()]).model_copy(
        update={"plan_id": "p1"}
    )
    second = _plan([_prompt_step(), _chat_step(), _decide_step()]).model_copy(
        update={"plan_id": "p2"}
    )
    tight_gpu = WorkerProfile(
        supported_task_types=frozenset({"inference", "python"}),
        gpu=WorkerGpu(
            devices=(GpuDevice(name="H200", memory_total_bytes=140 * 1024**3),)
        ),
        gpu_memory_fraction=0.4,
    )
    profiles = {
        "gpu-1": _gpu_profile(utilization=0.6),
        "gpu-2": _gpu_profile(utilization=0.9),
        "cpu-1": _cpu_profile(),
        "cpu-2": _cpu_profile(),
    }
    profiles["gpu-2"] = tight_gpu
    placements = compute_row_placements(
        {first.plan_id: first, second.plan_id: second},
        ["gpu-1", "gpu-2", "cpu-1", "cpu-2"],
        profiles,
    )
    for plan in (first, second):
        assert plan_worker(placements[plan.plan_id], plan, gpu=True) == "gpu-1"
        assert plan_worker(placements[plan.plan_id], plan, gpu=False) == "cpu-1"


def test_placement_refuses_two_plans_naming_two_models() -> None:
    first = _plan([_prompt_step(), _chat_step(), _decide_step()]).model_copy(
        update={"plan_id": "p1"}
    )
    other = _chat_step()
    other["id"] = "Reply"
    other["config"] = {
        "model": "other/model",
        "max_tokens": 128,
        "gpu_memory_utilization": 0.5,
    }
    second = _plan([_prompt_step(), other, _decide_step()]).model_copy(
        update={"plan_id": "p2"}
    )
    profiles = {
        "gpu-1": _gpu_profile(utilization=0.9),
        "gpu-2": _gpu_profile(utilization=0.9),
        "cpu-1": _cpu_profile(),
    }
    with pytest.raises(RowPlacementError, match="one compatible model placement"):
        compute_row_placements(
            {first.plan_id: first, second.plan_id: second},
            ["gpu-1", "gpu-2", "cpu-1"],
            profiles,
        )
