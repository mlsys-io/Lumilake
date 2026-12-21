"""Compute ``RowPlacement`` for every row-repeat plan once per job.

Placement is separate from the FlowMesh ``Schedule``: it binds each typed step
of a plan to one selected worker using the existing eligibility functions on
the step's ``RowResourceRequirement``. All GPU steps of one plan share one
compatible model placement (the serve task runs on that worker), and every
Python step of one plan runs in one CPU sandbox on one CPU worker. No eligible
worker is an error naming the repeat and step.
"""

from collections.abc import Mapping, Sequence

from lumilake_hook import WorkerProfile
from lumilake_server.data_specs import DataSpecModel, PythonData
from lumilake_server.runtime.protocol import HardwareRequirements
from lumilake_server.runtime.row_python import RowPythonPlacement
from lumilake_server.runtime.row_repeat_plan import (
    RowPlacement,
    RowRepeatPlan,
    RowStep,
    RowTaskType,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import (
    FlowmeshRuntimeManager,
    resolve_cpu,
    resolve_memory,
)
from lumilake_server.runtime.worker_capability import (
    holds_gpu_utilizations,
    profile_fits_gpu_request,
    session_limits_admit,
)
from lumilake_server.utils.utils import parse_memory_to_bytes

ROW_IPC_HOST_ROOT = "/run/ll-row/current"
"""The CPU host path FlowMesh binds into every eligible python task."""
ROW_IPC_CONTAINER_ROOT = "/mnt/ll-row"
"""The container-side path of the shared row IPC mount."""


class RowPlacementError(RuntimeError):
    """No eligible selected worker can run one row-repeat step."""


def row_step_needs_gpu(step: RowStep) -> bool:
    """True when a row step runs on a GPU worker: any non-Python step, or a
    Python step that asks for GPUs."""
    return step.requirement.task_type is not RowTaskType.PYTHON or (
        step.requirement.gpu is not None
    )


def row_step_data_spec(step: RowStep) -> DataSpecModel:
    """The data spec a row step's scheduler eligibility reads.

    A Python step carries its GPU request and memory limit as ``PythonData``;
    every other step keeps the task type alone.
    """
    if step.requirement.task_type.value == "python":
        return PythonData(
            gpu=step.requirement.gpu, memory_mb=step.requirement.memory_mb
        )
    return DataSpecModel()


def row_plan_gated_nodes(
    plans: Mapping[str, RowRepeatPlan],
) -> list[tuple[str, DataSpecModel]]:
    """The ``(task_type, data_spec)`` pairs of every step of every plan.

    The shape the scheduler's eligibility helpers read per runtime node, so a
    representative body step is gated exactly like an ordinary node.
    """
    return [
        (step.requirement.task_type.value, row_step_data_spec(step))
        for plan in plans.values()
        for step in plan.steps
    ]


def row_plan_gpu_utilizations(plans: Mapping[str, RowRepeatPlan]) -> frozenset[float]:
    """The card fractions the plans' GPU steps reserve for their engines."""
    return frozenset(
        step.requirement.gpu_memory_utilization
        for plan in plans.values()
        for step in plan.steps
        if row_step_needs_gpu(step)
        and step.requirement.gpu_memory_utilization is not None
    )


def graph_requires_gpu(graph: RuntimeGraph) -> bool:
    """True when a runtime graph or any of its row-repeat steps needs a GPU."""
    return any(
        FlowmeshRuntimeManager._runtime_op_requires_gpu(op)
        for op in graph.nodes.values()
    ) or any(
        row_step_needs_gpu(step)
        for plan in graph.row_repeats.values()
        for step in plan.steps
    )


def _gpu_step_fits(profile: WorkerProfile, step: RowStep) -> bool:
    requirement = step.requirement
    if not profile.has_gpu:
        return False
    if requirement.task_type.value not in profile.supported_task_types:
        return False
    if requirement.gpu is not None and not profile_fits_gpu_request(
        profile, requirement.gpu
    ):
        return False
    if requirement.gpu_memory_utilization is not None and not holds_gpu_utilizations(
        profile, {requirement.gpu_memory_utilization}
    ):
        return False
    return True


def _cpu_step_fits(
    profile: WorkerProfile,
    step: RowStep,
    job_cpu: int,
    job_memory_bytes: int | None,
) -> bool:
    if profile.has_gpu:
        return False
    if step.requirement.task_type.value not in profile.supported_task_types:
        return False
    if step.requirement.gpu is not None:
        return False
    memory_mb = step.requirement.memory_mb
    memory_bytes = job_memory_bytes if memory_mb is None else memory_mb * 1024**2
    return session_limits_admit(profile, job_cpu, memory_bytes)


def _check_one_model(
    plans: Sequence[RowRepeatPlan], gpu_steps: Sequence[RowStep]
) -> None:
    """Refuse GPU steps that name different models: one job runs one serve."""
    models = {
        step.requirement.model
        for step in gpu_steps
        if step.requirement.model is not None
    }
    if len(models) <= 1:
        return
    plan, first = next(
        (plan, step)
        for plan in plans
        for step in plan.steps
        if step.requirement.model is not None
    )
    raise RowPlacementError(
        f"row repeat '{plan.authored_id}' step '{first.authored_id}': GPU steps"
        f" name models {sorted(str(model) for model in models)}; one row repeat"
        " runs one serve task and needs one compatible model placement"
    )


def compute_row_placements(
    plans: Mapping[str, RowRepeatPlan],
    selected_workers: Sequence[str],
    profiles: Mapping[str, WorkerProfile],
    hardware: HardwareRequirements | None = None,
) -> dict[str, RowPlacement]:
    """Bind every step of every plan to one job-wide GPU and CPU worker.

    All GPU steps of all plans share one compatible model placement on one GPU
    worker, and every Python step of every plan runs in one CPU sandbox on one
    CPU worker. ``profiles`` maps each selected worker id to its placement
    facts, as at schedule validation. Raises :class:`RowPlacementError` naming
    the repeat and step when one worker cannot carry every step.
    """
    if not plans:
        return {}
    ordered_plans = [plans[plan_id] for plan_id in sorted(plans)]
    job_cpu = resolve_cpu(hardware)
    job_memory_bytes = parse_memory_to_bytes(resolve_memory(hardware))
    ordered_workers = sorted(selected_workers)
    gpu_steps = [
        (plan, step)
        for plan in ordered_plans
        for step in plan.steps
        if row_step_needs_gpu(step)
    ]
    cpu_steps = [
        (plan, step)
        for plan in ordered_plans
        for step in plan.steps
        if not row_step_needs_gpu(step)
    ]
    _check_one_model(ordered_plans, [step for _, step in gpu_steps])
    gpu_worker: str | None = None
    if gpu_steps:
        gpu_worker = next(
            (
                worker
                for worker in ordered_workers
                if worker in profiles
                and all(_gpu_step_fits(profiles[worker], step) for _, step in gpu_steps)
            ),
            None,
        )
        if gpu_worker is None:
            plan, first = gpu_steps[0]
            raise RowPlacementError(
                f"row repeat '{plan.authored_id}' step '{first.authored_id}':"
                " no selected GPU worker can run every GPU step of the job"
                " with one compatible model placement"
            )
    cpu_worker: str | None = None
    if cpu_steps:
        cpu_worker = next(
            (
                worker
                for worker in ordered_workers
                if worker in profiles
                and all(
                    _cpu_step_fits(profiles[worker], step, job_cpu, job_memory_bytes)
                    for _, step in cpu_steps
                )
            ),
            None,
        )
        if cpu_worker is None:
            plan, first = cpu_steps[0]
            raise RowPlacementError(
                f"row repeat '{plan.authored_id}' step '{first.authored_id}':"
                " no selected CPU worker can run every Python step of the job"
                " in one sandbox"
            )
    placements: dict[str, RowPlacement] = {}
    for plan in ordered_plans:
        step_workers: dict[str, str] = {}
        for step in plan.steps:
            if row_step_needs_gpu(step):
                if gpu_worker is None:
                    raise RowPlacementError(
                        f"row repeat '{plan.authored_id}' step"
                        f" '{step.authored_id}': no GPU worker was placed"
                    )
                step_workers[step.step_id] = gpu_worker
            else:
                if cpu_worker is None:
                    raise RowPlacementError(
                        f"row repeat '{plan.authored_id}' step"
                        f" '{step.authored_id}': no CPU worker was placed"
                    )
                step_workers[step.step_id] = cpu_worker
        placements[plan.plan_id] = RowPlacement(
            plan_id=plan.plan_id,
            step_workers=step_workers,
        )
    return placements


def plan_worker(placement: RowPlacement, plan: RowRepeatPlan, gpu: bool) -> str | None:
    """The one worker of ``placement`` running ``plan``'s GPU or CPU steps."""
    workers = {
        placement.step_workers[step.step_id]
        for step in plan.steps
        if row_step_needs_gpu(step) is gpu
    }
    if not workers:
        return None
    if len(workers) != 1:
        raise RowPlacementError(
            f"row repeat '{plan.authored_id}': steps do not share one"
            f" {'GPU' if gpu else 'CPU'} worker: {sorted(workers)}"
        )
    return next(iter(workers))


def python_placement(
    plan: RowRepeatPlan,
    placement: RowPlacement,
) -> RowPythonPlacement | None:
    """The closed CPU placement for ``plan``'s Python child, or ``None``."""
    worker = plan_worker(placement, plan, gpu=False)
    if worker is None:
        return None
    return RowPythonPlacement(
        worker_id=worker,
        ipc_host_root=ROW_IPC_HOST_ROOT,
        ipc_container_root=ROW_IPC_CONTAINER_ROOT,
    )
