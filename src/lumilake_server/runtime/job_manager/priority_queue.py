"""Priority queue-based job manager with starvation avoidance."""

import asyncio
import hashlib
import logging
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol

from lumilake import envs
from lumilake.log import Logger, LogLevel, init_child_logger
from lumilake_server.runtime.capacity import FreeCapacity
from lumilake_server.runtime.optimizer.base import BaseOptimizer
from lumilake_server.runtime.protocol import HardwareRequirements, Priority
from lumilake_server.runtime.worker_capability import (
    SessionLane,
    cpu_required_task_types,
    python_step_session_lane,
    python_steps_gpu_requests,
    requires_cpu_worker,
)
from lumilake_server.utils.utils import unique_id

from .base import (
    AbortReason,
    BaseJobManager,
    BatchReservation,
    BatchSelection,
    Job,
    WorkflowItem,
    format_workflow_item,
)
from .cluster_algo.clustering import select_affinity_batch_ids
from .cost import CostParams
from .policies import create_scheduling_policy

HardwareSignature = tuple[int | None, str | None, int | None, str | None, str | None]
"""Stable tuple form of ``HardwareRequirements`` used inside the partition key.

``(None, None, None, None, None)`` represents "use env defaults" so jobs that
omit the override co-batch with each other.
"""

PartitionKey = (
    tuple[str, str | None, str | None, str | None, str, HardwareSignature]
    | tuple[str, str | None, str | None, str | None, str, HardwareSignature, bool]
    | tuple[
        str,
        str | None,
        str | None,
        str | None,
        str,
        HardwareSignature,
        bool | None,
        str,
    ]
)
"""``(principal_id, dispatch_token, api_credential_digest,
data_credential_digest, optimizer_type, hardware_signature[, requires_gpu])`` —
two requests share a FlowMesh dispatch iff their partition keys are equal. The
API and data credential digests are included so a batch never mixes jobs with
different caller-supplied credentials or different lum.id/data job tokens. When
capacity-aware selection is on, ``requires_gpu`` is appended so a busy GPU group
never suppresses CPU-only items in the same principal/token/credential/
optimizer/hardware class; with it off the key omits ``requires_gpu``, so CPU
and GPU items share a partition.
"""


def _partition_hardware(partition: PartitionKey) -> HardwareSignature:
    """The hardware signature of a partition, by name rather than position."""
    _principal, _token, _api_digest, _data_digest, _optimizer, hardware, *_rest = (
        partition
    )
    return hardware


def _partition_requires_gpu(partition: PartitionKey) -> bool:
    """Whether a capacity-aware partition is the GPU class (``False`` when the
    key carries no CPU/GPU element)."""
    _principal, _token, _api_digest, _data_digest, _optimizer, _hardware, *rest = (
        partition
    )
    return bool(rest[0]) if rest else False


def _item_isolation(item: WorkflowItem) -> str | None:
    return item.request_id if item.config.isolate_dispatch else None


class WorkerHardwareCheck(Protocol):
    """Whether a worker profile meets a hardware requirement. ``session_lane``
    holds the memory the work's python steps ask for per worker group, in MiB
    (``None`` for a step on the job's memory); see
    ``LumilakeServer._worker_meets_hardware``."""

    def __call__(
        self,
        worker_profile: Any,
        hardware: Any,
        /,
        *,
        session_lane: SessionLane = ...,
    ) -> bool: ...


def _meets_any_hardware(
    worker_profile: Any,
    hardware: Any,
    /,
    *,
    session_lane: SessionLane = SessionLane(),
) -> bool:
    return True


PartitionLane = tuple[PartitionKey, SessionLane]
"""``(partition, python_step_session_lane)``: the items of a partition that share
one placement test. Python steps must also fit each worker's session limits, so
a partition's python items can be unplaceable while its other items are not."""


def _lane_of(partition: PartitionKey, item: WorkflowItem) -> PartitionLane:
    return (partition, item.python_step_session_lane)


def _hardware_signature(hw: HardwareRequirements | None) -> HardwareSignature:
    if hw is None:
        return (None, None, None, None, None)
    return (hw.cpu, hw.memory, hw.gpu, hw.gpu_memory, hw.gpu_model)


@dataclass(slots=True, frozen=True)
class _ReservationPayload:
    """Deferred mutations carried by a :class:`BatchReservation`."""

    selected_workflow_ids: frozenset[str]
    miss_increment_targets: tuple[str, ...]
    rr_partition_to_advance: PartitionKey | None
    user_rr_priorities_to_advance: tuple[Priority, ...]


DEFAULT_QUANTUMS: dict[Priority, int] = {
    Priority.HIGH: envs.LUMILAKE_QUEUE_QUANTUM_HIGH,
    Priority.MEDIUM: envs.LUMILAKE_QUEUE_QUANTUM_MEDIUM,
    Priority.LOW: envs.LUMILAKE_QUEUE_QUANTUM_LOW,
}


class PriorityJobManager(BaseJobManager):
    """Job manager with per-priority queues and starvation avoidance."""

    def __init__(
        self,
        optimizer: BaseOptimizer,
        quantums: dict[Priority, int] | None = None,
        starvation_limit: int = envs.LUMILAKE_STARVATION_LIMIT,
        default_optimizer_type: str = envs.LUMILAKE_DEFAULT_OPTIMIZER,
        cpu_worker_group_size: int = envs.LUMILAKE_CPU_WORKER_GROUP_SIZE,
        gpu_worker_group_size: int = envs.LUMILAKE_GPU_WORKER_GROUP_SIZE,
        policy: str = envs.LUMILAKE_SCHEDULER_POLICY,
        cost_params: CostParams | None = None,
        clock: Callable[[], float] = time.monotonic,
        worker_meets_hardware: WorkerHardwareCheck | None = None,
        unsatisfiable_dwell_observations: int = (
            envs.LUMILAKE_UNSATISFIABLE_DWELL_OBSERVATIONS
        ),
        unsatisfiable_dwell_seconds: float = (
            envs.LUMILAKE_UNSATISFIABLE_DWELL_SECONDS
        ),
        capacity_aware_selection: bool = envs.LUMILAKE_CAPACITY_AWARE_SELECTION,
        logger: Logger | None = None,
        log_level: LogLevel | None = None,
    ) -> None:
        self._optimizer = optimizer
        self._quantums = DEFAULT_QUANTUMS.copy()
        if quantums is not None:
            self._quantums.update(quantums)
        for priority in Priority:
            self._quantums.setdefault(priority, 1)
        self._starvation_limit = starvation_limit
        self._cpu_worker_group_size = max(0, cpu_worker_group_size)
        self._gpu_worker_group_size = max(0, gpu_worker_group_size)
        # A partition must be observed unsatisfiable against total capacity
        # across this many consecutive scheduler iterations before it is
        # failed as permanently unsatisfiable. Guards against transient fleet
        # blips (workers briefly deregistered) being mistaken for impossible
        # requirements.
        self._unsatisfiable_dwell_observations = max(
            1, unsatisfiable_dwell_observations
        )
        # The partition must also have been continuously unsatisfiable for at
        # least this many seconds. The observation count alone is not a dwell
        # in time: when there is queued work and some free capacity the
        # scheduler loop can iterate in milliseconds, so a count-only guard
        # would let a fleet blip that outlasts a few fast iterations destroy
        # queued work. The elapsed time is what actually survives a blip.
        self._unsatisfiable_dwell_seconds = max(0.0, unsatisfiable_dwell_seconds)
        # Consecutive observations each present partition lane has been
        # unsatisfiable against total capacity, keyed by the wall-clock time
        # the current unsatisfiable run began. Reset whenever a lane becomes
        # satisfiable again. The count stops a single stale snapshot from
        # arming the timer; the elapsed time is what survives a blip.
        self._unsatisfiable_since: dict[PartitionLane, float] = {}
        self._unsatisfiable_count: dict[PartitionLane, int] = {}
        # Whether the partition key carries the ``requires_gpu`` split. Mirrors
        # the server's capacity-aware-selection lever: when off, the key drops
        # ``requires_gpu`` so CPU and GPU items in the same principal/token/
        # credential/optimizer/hardware class share a partition (head-of-line
        # blocking applies within it).
        self._capacity_aware_selection = capacity_aware_selection
        self._policy = policy
        self.logger = init_child_logger("JobManager", logger, log_level)
        self._policy_impl = create_scheduling_policy(
            policy,
            cost_params=cost_params,
            clock=clock,
            logger=self.logger,
        )
        # Callable ``(worker_profile, HardwareRequirements) -> bool`` used to
        # filter candidate workers by hardware when capacity is supplied.
        # Defaults to accepting every worker so selection is unconstrained when
        # the server does not wire a checker.
        self._worker_meets_hardware = worker_meets_hardware or _meets_any_hardware
        # Normalize None optimizer_type to this default before partitioning so
        # two requests that are semantically equivalent (both fall back to the
        # server default) are co-batched rather than split into separate batches.
        self._default_optimizer_type = default_optimizer_type
        # Per-priority, per-user queues.
        self._queues: dict[Priority, dict[str, deque[WorkflowItem]]] = {
            priority: {} for priority in Priority
        }
        # Round-robin order of user IDs per priority.
        self._rr_user_order: dict[Priority, deque[str]] = {
            priority: deque() for priority in Priority
        }
        # Round-robin order of (principal_id, dispatch_token, api_credential_digest,
        # data_credential_digest, optimizer_type, hardware_signature, requires_gpu)
        # partitions across all priorities. select_batch picks one partition per round
        # so a single FlowMesh dispatch never spans principals, tokens, API or data
        # credentials, optimizer types, hardware requirements, or CPU/GPU class. Set
        # mirrors the deque for O(1) membership.
        self._rr_partition_order: deque[PartitionKey] = deque()
        self._rr_partition_members: set[PartitionKey] = set()
        self._items: dict[str, WorkflowItem] = {}
        self._lock = asyncio.Lock()
        self._not_empty = asyncio.Event()
        # At most one outstanding reserve_batch reservation. Subsequent
        # reserve_batch calls raise until commit/abort releases this slot.
        self._active_reservation: BatchReservation | None = None
        self.logger.info(
            "Scheduling policy active: %s (resolved to %s)",
            self._policy,
            type(self._policy_impl).__name__,
        )

    @staticmethod
    def _redact_partition(
        partition: PartitionKey,
    ) -> (
        tuple[str, str, str, str, str, HardwareSignature]
        | tuple[str, str, str, str, str, HardwareSignature, bool]
        | tuple[str, str, str, str, str, HardwareSignature, bool | None, str]
    ):
        """Render a partition for logs without leaking the bearer token or the
        credential digests."""
        (
            principal_id,
            token,
            credential_digest,
            data_credential_digest,
            optimizer_type,
            hardware,
            *rest,
        ) = partition
        if token is None:
            token_rendered = "no-token"
        else:
            token_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:8]
            token_rendered = f"tok:{token_digest}"
        if credential_digest is None:
            credential_rendered = "no-credential"
        else:
            credential_rendered = f"cred:{credential_digest[:8]}"
        data_rendered = (
            "no-data-credential"
            if data_credential_digest is None
            else f"data:{data_credential_digest[:8]}"
        )
        redacted: tuple[str, str, str, str, str, HardwareSignature] = (
            principal_id,
            token_rendered,
            credential_rendered,
            data_rendered,
            optimizer_type,
            hardware,
        )
        if len(rest) > 1 and isinstance(rest[1], str):
            gpu = rest[0] if isinstance(rest[0], bool) else None
            return (*redacted, gpu, rest[1])
        if rest and isinstance(rest[0], bool):
            return (*redacted, rest[0])
        return redacted

    def _partition_of(self, item: WorkflowItem) -> PartitionKey:
        base = (
            item.config.principal_id,
            item.dispatch_token,
            item.api_credential_digest,
            item.data_credential_digest,
            item.config.optimizer_type or self._default_optimizer_type,
            _hardware_signature(item.config.hardware_requirements),
        )
        if not self._capacity_aware_selection:
            key: PartitionKey = base
        else:
            key = (*base, item.requires_gpu)
        if item.config.isolate_dispatch:
            if len(key) == 6:
                return (*key, None, item.request_id)
            return (*key, item.request_id)
        return key

    def _partition_group_sizes(self, partition: PartitionKey) -> tuple[int, int]:
        """``(cpu_group_size, gpu_group_size)`` one dispatch of ``partition`` claims."""
        requires_gpu = _partition_requires_gpu(partition)
        return (
            self._cpu_worker_group_size,
            self._gpu_worker_group_size if requires_gpu else 0,
        )

    def _partition_dispatch_count(
        self,
        partition: PartitionKey,
        capacity: FreeCapacity,
        candidates: list[WorkflowItem],
    ) -> int:
        """Whole dispatches of ``partition`` the idle workers can serve at once.

        Workers must meet the partition's hardware when the capacity snapshot carries
        profiles, a GPU dispatch is bounded by its CPU group too, and a CPU worker must
        advertise every gated task type the work needs and each GPU python step needs a
        GPU worker that runs python and carries its request. A configured CPU group of
        zero still claims one CPU worker when the work has a CPU-only node (as dispatch
        does). The task types are those of all ``candidates``, a conservative bound: the
        batch actually selected needs a subset of them.
        """
        cpu_group_size, gpu_group_size = self._partition_group_sizes(partition)
        nodes = [
            (op.task_type, op.data_spec)
            for item in candidates
            for op in item.runtime_graph.nodes.values()
        ]
        if cpu_group_size <= 0 and requires_cpu_worker(nodes):
            cpu_group_size = 1
        return capacity.dispatch_count(
            cpu_group_size=cpu_group_size,
            gpu_group_size=gpu_group_size,
            worker_meets_hardware=partial(
                self._worker_meets_hardware,
                session_lane=SessionLane.union(
                    *(item.python_step_session_lane for item in candidates)
                ),
            ),
            hardware=self._hardware_from_signature(_partition_hardware(partition)),
            required_task_types=cpu_required_task_types(nodes),
            required_gpu_requests=python_steps_gpu_requests(spec for _, spec in nodes),
        )

    def _partition_eligible(
        self,
        partition: PartitionKey,
        capacity: FreeCapacity,
        session_lane: SessionLane = SessionLane(),
    ) -> bool:
        """True when ``capacity`` holds enough idle workers to run ``partition``.

        A GPU-requiring partition needs both the CPU and GPU group sizes (the
        dispatch path always claims a CPU group alongside a GPU group); a
        CPU-only partition needs only the CPU group size. When the capacity
        snapshot carries worker profiles, the candidate workers must also meet
        the partition's hardware signature, so selection never picks a
        partition that cannot be claimed. ``session_lane``, the memory the
        items' python steps ask for per worker group, holds the workers to their
        session limits too.
        """
        cpu_group_size, gpu_group_size = self._partition_group_sizes(partition)
        if not capacity.can_satisfy(
            cpu_group_size=cpu_group_size, gpu_group_size=gpu_group_size
        ):
            return False
        if not capacity.profiles:
            return True
        hardware = self._hardware_from_signature(_partition_hardware(partition))
        return capacity.can_satisfy_hardware(
            cpu_group_size=cpu_group_size,
            gpu_group_size=gpu_group_size,
            worker_meets_hardware=partial(
                self._worker_meets_hardware, session_lane=session_lane
            ),
            hardware=hardware,
        )

    @staticmethod
    def _hardware_from_signature(
        signature: HardwareSignature,
    ) -> HardwareRequirements | None:
        """Rebuild a :class:`HardwareRequirements` from a partition signature.

        ``(None, None, None, None, None)`` means "use env defaults" and maps to
        ``None`` so the hardware filter degrades to "no constraint".
        """
        cpu, memory, gpu, gpu_memory, gpu_model = signature
        if (
            cpu is None
            and memory is None
            and gpu is None
            and gpu_memory is None
            and gpu_model is None
        ):
            return None
        return HardwareRequirements(
            cpu=cpu,
            memory=memory,
            gpu=gpu,
            gpu_memory=gpu_memory,
            gpu_model=gpu_model,
        )

    @staticmethod
    def _queue_owner_id(item: WorkflowItem) -> str:
        return item.config.user_id

    def _queue_sizes_by_priority(self) -> dict[str, int]:
        return {
            priority.value: self._priority_queue_size(priority) for priority in Priority
        }

    def _quantums_by_priority(self) -> dict[str, int]:
        return {priority.value: self._quantums[priority] for priority in Priority}

    async def enqueue(
        self,
        job: Job,
    ) -> list[WorkflowItem]:
        now = time.time()
        workflow_items: list[WorkflowItem] = []
        for graph_name, runtime_graph in job.runtime_graphs.items():
            data_profile_graph = job.data_profile_graphs[graph_name]
            dsl_graph = job.dsl_graphs[graph_name]
            slice_meta = job.workflow_slices[graph_name]
            workflow_id = unique_id()
            workflow_items.append(
                WorkflowItem(
                    workflow_id=workflow_id,
                    request_id=job.request_id,
                    graph_name=graph_name,
                    public_graph_name=slice_meta.public_graph_name,
                    slice_index=slice_meta.slice_index,
                    slice_start=slice_meta.slice_start,
                    slice_length=slice_meta.slice_length,
                    total_length=slice_meta.total_length,
                    template_hash=slice_meta.template_hash,
                    varying_input_keys=slice_meta.varying_input_keys,
                    whole_set=slice_meta.whole_set,
                    runtime_graph=runtime_graph,
                    data_profile_graph=data_profile_graph,
                    dsl_graph=dsl_graph,
                    config=job.config,
                    enqueued_at=now,
                    dispatch_token=job.dispatch_token,
                    api_credential_digest=job.api_credential_digest,
                    data_credential_digest=job.data_credential_digest,
                    data_token=job.data_token,
                    requires_gpu=job.requires_gpu.get(graph_name, False),
                    python_step_session_lane=python_step_session_lane(
                        (op.task_type, op.data_spec)
                        for op in runtime_graph.nodes.values()
                    ),
                )
            )
        async with self._lock:
            for item in workflow_items:
                owner_id = self._queue_owner_id(item)
                user_queues = self._queues[job.config.priority]
                if owner_id not in user_queues:
                    user_queues[owner_id] = deque()
                    self._rr_user_order[job.config.priority].append(owner_id)
                user_queues[owner_id].append(item)
                self._items[item.workflow_id] = item
                partition: PartitionKey = self._partition_of(item)
                if partition not in self._rr_partition_members:
                    self._rr_partition_members.add(partition)
                    self._rr_partition_order.append(partition)
            self._not_empty.set()
            self.logger.debug(
                "Enqueued request=%s priority=%s workflows=%d queue_sizes=%s",
                job.request_id,
                job.config.priority.value,
                len(workflow_items),
                self._queue_sizes_by_priority(),
            )
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(
                    "Enqueued items=%s",
                    [format_workflow_item(item) for item in workflow_items],
                )
        return workflow_items

    async def has_work(self) -> bool:
        async with self._lock:
            return any(
                self._priority_queue_size(priority) > 0 for priority in self._queues
            )

    async def wait_for_work(self) -> None:
        if await self.has_work():
            return
        await self._not_empty.wait()

    async def get_pending_stats(self) -> tuple[int, float | None]:
        async with self._lock:
            pending = 0
            oldest_enqueued_at: float | None = None
            for priority in Priority:
                for queue in self._queues[priority].values():
                    pending += len(queue)
                    for item in queue:
                        if (
                            oldest_enqueued_at is None
                            or item.enqueued_at < oldest_enqueued_at
                        ):
                            oldest_enqueued_at = item.enqueued_at
            return pending, oldest_enqueued_at

    def get_workflow(self, workflow_id: str) -> WorkflowItem:
        return self._items[workflow_id]

    def finalize_workflows(self, workflow_ids: Iterable[str]) -> None:
        for workflow_id in workflow_ids:
            self._items.pop(workflow_id, None)

    async def remove_workflows(self, workflow_ids: Iterable[str]) -> None:
        """Drop workflows from the queue entirely (queues and metadata).

        Used when a batch is abandoned without committing — e.g. the worker
        admission wait gave up — so the workflows do not re-select and keep
        starving the queue behind them.
        """
        remove_set = set(workflow_ids)
        if not remove_set:
            return
        async with self._lock:
            for priority, user_queues in self._queues.items():
                if not user_queues:
                    continue
                for user_id in list(user_queues.keys()):
                    queue = user_queues[user_id]
                    filtered = deque(
                        item for item in queue if item.workflow_id not in remove_set
                    )
                    if filtered:
                        user_queues[user_id] = filtered
                    else:
                        del user_queues[user_id]
                self._prune_empty_user_queues_locked(priority)
            for workflow_id in remove_set:
                self._items.pop(workflow_id, None)
            remaining_partitions = {
                self._partition_of(item)
                for priority in Priority
                for queue in self._queues[priority].values()
                for item in queue
            }
            stale_partitions = self._rr_partition_members - remaining_partitions
            if stale_partitions:
                self._rr_partition_members -= stale_partitions
                self._rr_partition_order = deque(
                    partition
                    for partition in self._rr_partition_order
                    if partition not in stale_partitions
                )
            if not any(
                self._priority_queue_size(priority) > 0 for priority in self._queues
            ):
                self._not_empty.clear()

    async def permanently_unsatisfiable(
        self, total_capacity: FreeCapacity
    ) -> list[WorkflowItem]:
        """Return queued items whose partition no worker can ever satisfy.

        ``total_capacity`` must describe every registered worker (busy or
        idle). A partition is only reported once it has been observed
        unsatisfiable against total capacity across
        ``_unsatisfiable_dwell_observations`` consecutive scheduler
        iterations AND for at least ``_unsatisfiable_dwell_seconds``, so a
        transient fleet blip (workers briefly deregistered) is not mistaken
        for an impossible requirement. A genuinely impossible partition (e.g.
        a ``gpu_model`` no worker has) is unsatisfiable on every observation
        and fails after the dwell. The caller should fail the returned items
        loudly and drop them from the queue rather than leaving them to sit
        silently forever.
        """
        async with self._lock:
            present_lanes: set[PartitionLane] = set()
            for priority in Priority:
                for queue in self._queues[priority].values():
                    for item in queue:
                        present_lanes.add(_lane_of(self._partition_of(item), item))
            # Advance the dwell for every present lane: record the start of an
            # unsatisfiable run and count it, reset both when satisfiable.
            # Lanes that drained from the queue are forgotten.
            for lane in list(self._unsatisfiable_since):
                if lane not in present_lanes:
                    del self._unsatisfiable_since[lane]
                    del self._unsatisfiable_count[lane]
            now = time.monotonic()
            for lane in present_lanes:
                partition, session_lane = lane
                if self._partition_eligible(partition, total_capacity, session_lane):
                    self._unsatisfiable_since.pop(lane, None)
                    self._unsatisfiable_count.pop(lane, None)
                    continue
                self._unsatisfiable_since.setdefault(lane, now)
                self._unsatisfiable_count[lane] = (
                    self._unsatisfiable_count.get(lane, 0) + 1
                )
            doomed_lanes = {
                lane
                for lane, since in self._unsatisfiable_since.items()
                if now - since >= self._unsatisfiable_dwell_seconds
                and self._unsatisfiable_count[lane]
                >= self._unsatisfiable_dwell_observations
            }
            if not doomed_lanes:
                return []
            return [
                item
                for priority in Priority
                for queue in self._queues[priority].values()
                for item in queue
                if _lane_of(self._partition_of(item), item) in doomed_lanes
            ]

    async def reserve_batch(
        self,
        batch_size: int,
        *,
        capacity: FreeCapacity | None = None,
    ) -> BatchReservation | None:
        """Compute the next batch without mutating queue state.

        See :class:`BatchReservation` — the returned handle must be either
        committed (``commit_reservation``) or aborted (``abort_reservation``).

        When ``capacity`` is given, partitions the current free capacity cannot
        run are excluded from selection before the round-robin pick and before
        starvation pinning, and so are candidates whose python steps need more
        than the capacity's workers admit. Once the anchor partition and its
        candidates are chosen, the policy is told how many whole dispatches
        ``capacity`` can serve for them (``None`` without ``capacity``) before it
        selects. When a candidate is starved, the batch is filled by the
        starvation path (starved items first, then affinity clustering pinned
        around them) and the policy is not called; otherwise the policy selects
        the batch.
        """
        if batch_size <= 0:
            batch_size = 1

        async with self._lock:
            if self._active_reservation is not None:
                raise RuntimeError(
                    "PriorityJobManager already has an outstanding reservation; "
                    "commit or abort it before reserving another batch."
                )
            present_partitions: set[PartitionKey] = set()
            present_lanes: set[PartitionLane] = set()
            items_by_partition: dict[PartitionKey, int] = {}
            starved_global: list[WorkflowItem] = []
            for priority in Priority:
                for queue in self._queues[priority].values():
                    for item in queue:
                        partition: PartitionKey = self._partition_of(item)
                        present_partitions.add(partition)
                        present_lanes.add(_lane_of(partition, item))
                        items_by_partition[partition] = (
                            items_by_partition.get(partition, 0) + 1
                        )
                        if item.miss_count >= self._starvation_limit:
                            starved_global.append(item)

            eligible_lanes: set[PartitionLane] | None = None
            if capacity is not None:
                eligible_lanes = {
                    lane
                    for lane in present_lanes
                    if self._partition_eligible(lane[0], capacity, lane[1])
                }
                starved_global = [
                    item
                    for item in starved_global
                    if _lane_of(self._partition_of(item), item) in eligible_lanes
                ]
                present_partitions = {partition for partition, _ in eligible_lanes}

            if not present_partitions:
                self._not_empty.clear()
                return None

            anchor_partition: PartitionKey
            rr_partition_to_advance: PartitionKey | None = None
            if starved_global:
                head = starved_global[0]
                anchor_partition = self._partition_of(head)
            else:
                picked = self._pick_partition_round_robin_locked(present_partitions)
                if picked is None:
                    # Deque drifted from present_partitions; reseed so RR
                    # rotates across every present partition next round.
                    for partition in sorted(
                        present_partitions,
                        key=lambda p: (
                            p[0],
                            p[1] or "",
                            p[2] or "",
                            p[3],
                            tuple("" if v is None else str(v) for v in p[4]),
                            tuple("" if v is None else str(v) for v in p[5:]),
                        ),
                    ):
                        if partition not in self._rr_partition_members:
                            self._rr_partition_members.add(partition)
                            self._rr_partition_order.append(partition)
                    picked = self._pick_partition_round_robin_locked(
                        present_partitions
                    ) or next(iter(present_partitions))
                anchor_partition = picked
                rr_partition_to_advance = picked

            candidates, user_rr_priorities_to_advance = (
                self._build_candidate_pool_for_partition_locked(
                    anchor_partition, eligible_lanes
                )
            )
            if not candidates:
                self._not_empty.clear()
                return None
            self._policy_impl.observe_free_lanes(
                self._partition_dispatch_count(anchor_partition, capacity, candidates)
                if capacity is not None
                else None
            )

            queue_sizes = self._queue_sizes_by_priority()
            candidate_by_priority = {priority.value: 0 for priority in Priority}
            candidate_by_user: dict[str, int] = {}
            for item in candidates:
                candidate_by_priority[item.config.priority.value] += 1
                owner_id = self._queue_owner_id(item)
                candidate_by_user[owner_id] = candidate_by_user.get(owner_id, 0) + 1
            self.logger.debug(
                "Candidate pool anchor=%s size=%d batch_size=%d quantums=%s "
                "queue_sizes=%s items_by_partition=%s "
                "candidate_by_priority=%s candidate_by_user=%s",
                self._redact_partition(anchor_partition),
                len(candidates),
                batch_size,
                self._quantums_by_priority(),
                queue_sizes,
                {
                    self._redact_partition(partition): count
                    for partition, count in items_by_partition.items()
                },
                candidate_by_priority,
                candidate_by_user,
            )
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(
                    "Candidate pool items=%s",
                    [format_workflow_item(item) for item in candidates],
                )

            starved = [
                item for item in candidates if item.miss_count >= self._starvation_limit
            ]
            item_map = {item.workflow_id: item for item in candidates}
            if starved:
                clustering_start = time.perf_counter()
                base_batch_ids = select_affinity_batch_ids(
                    {item.workflow_id: item.runtime_graph for item in candidates},
                    {item.workflow_id: item.enqueued_at for item in candidates},
                    batch_size,
                    pinned_ids=[
                        item.workflow_id
                        for item in sorted(starved, key=lambda node: node.enqueued_at)
                    ],
                )
                clustering_seconds = time.perf_counter() - clustering_start
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(
                        "Affinity selected ids=%s",
                        [
                            format_workflow_item(item_map[workflow_id])
                            for workflow_id in base_batch_ids
                            if workflow_id in item_map
                        ],
                    )
                selected_ids = self._apply_starvation_policy(
                    candidates, base_batch_ids, batch_size
                )
            else:
                clustering_start = time.perf_counter()
                selected_ids = self._policy_impl.select_batch(candidates, batch_size)
                clustering_seconds = time.perf_counter() - clustering_start
            if starved:
                self.logger.info(
                    "Starvation override: forced=%d selected=%d forced_items=%s",
                    len(starved),
                    len(selected_ids),
                    [format_workflow_item(item) for item in starved],
                )
            else:
                self.logger.debug("Selected batch size=%d", len(selected_ids))

            if self.logger.isEnabledFor(logging.DEBUG):
                selected_names = [
                    format_workflow_item(item_map[workflow_id])
                    for workflow_id in selected_ids
                    if workflow_id in item_map
                ]
                self.logger.debug("Selected batch items=%s", selected_names)

            selected_items = [item_map[workflow_id] for workflow_id in selected_ids]
            selected_set = frozenset(selected_ids)
            miss_increment_targets = tuple(
                item.workflow_id
                for item in candidates
                if item.workflow_id not in selected_set
            )

            # All items in a single user queue share priority + config, so the
            # first item's config is representative for the whole batch.
            config = selected_items[0].config.model_copy(deep=True)
            runtime_graphs = {
                item.workflow_id: item.runtime_graph for item in selected_items
            }
            data_profile_graphs = {
                item.workflow_id: item.data_profile_graph for item in selected_items
            }
            selection = BatchSelection(
                workflows=selected_items,
                runtime_graphs=runtime_graphs,
                data_profile_graphs=data_profile_graphs,
                config=config,
                clustering_seconds=clustering_seconds,
            )
            payload = _ReservationPayload(
                selected_workflow_ids=selected_set,
                miss_increment_targets=miss_increment_targets,
                rr_partition_to_advance=rr_partition_to_advance,
                user_rr_priorities_to_advance=user_rr_priorities_to_advance,
            )
            reservation = BatchReservation(selection=selection, _payload=payload)
            self._active_reservation = reservation
            return reservation

    async def commit_reservation(self, reservation: BatchReservation) -> None:
        async with self._lock:
            if self._active_reservation is not reservation:
                raise RuntimeError(
                    "commit_reservation: reservation is not the active one"
                )
            payload: _ReservationPayload = reservation._payload
            selected_set = payload.selected_workflow_ids
            # 0. Charge attained service for committed items (not on selection,
            # so aborted reservations do not corrupt the accounting).
            self._policy_impl.on_commit(reservation.selection.workflows)
            # 1. Bump miss counters for non-selected candidates.
            for workflow_id in payload.miss_increment_targets:
                item = self._items.get(workflow_id)
                if item is not None:
                    item.miss_count += 1
            # 2. Remove selected items from per-priority queues.
            for priority, user_queues in self._queues.items():
                if not user_queues:
                    continue
                for user_id in list(user_queues.keys()):
                    queue = user_queues[user_id]
                    filtered = deque(
                        item for item in queue if item.workflow_id not in selected_set
                    )
                    if filtered:
                        user_queues[user_id] = filtered
                    else:
                        del user_queues[user_id]
                self._prune_empty_user_queues_locked(priority)
            # 3. Drop RR partitions whose queues drained completely.
            remaining_partitions = {
                self._partition_of(item)
                for priority in Priority
                for queue in self._queues[priority].values()
                for item in queue
            }
            stale_partitions = self._rr_partition_members - remaining_partitions
            if stale_partitions:
                self._rr_partition_members -= stale_partitions
                self._rr_partition_order = deque(
                    partition
                    for partition in self._rr_partition_order
                    if partition not in stale_partitions
                )
            # 4. Advance the RR pointer past the picked partition.
            if payload.rr_partition_to_advance is not None:
                self._advance_partition_round_robin_locked(
                    payload.rr_partition_to_advance
                )
            # 5. Advance per-priority user-level RR pointers that were
            # consulted during reserve_batch.
            for priority in payload.user_rr_priorities_to_advance:
                self._advance_user_round_robin_locked(priority)
            self.logger.debug(
                "Post-commit queue_sizes=%s",
                self._queue_sizes_by_priority(),
            )
            if not any(
                self._priority_queue_size(priority) > 0 for priority in self._queues
            ):
                self._not_empty.clear()
            self._active_reservation = None

    async def abort_reservation(
        self,
        reservation: BatchReservation,
        *,
        reason: AbortReason = AbortReason.POLICY,
    ) -> None:
        async with self._lock:
            if self._active_reservation is not reservation:
                raise RuntimeError(
                    "abort_reservation: reservation is not the active one"
                )
            self._active_reservation = None
            if reason == AbortReason.CAPACITY:
                self.logger.debug(
                    "Aborted reservation for capacity (selected=%d)",
                    len(reservation.selection.workflows),
                )

    def _build_candidate_pool_for_partition_locked(
        self,
        partition: PartitionKey,
        eligible_lanes: set[PartitionLane] | None,
    ) -> tuple[list[WorkflowItem], tuple[Priority, ...]]:
        """Peek the candidate pool plus the priorities whose user-level RR
        pointer should be rotated by ``commit_reservation``.
        """
        candidates: list[WorkflowItem] = []
        priorities_to_advance: list[Priority] = []
        for priority in Priority:
            quantum = max(0, self._quantums.get(priority, 0))
            if quantum == 0:
                continue
            picked, advance = self._peek_round_robin_for_partition_locked(
                priority, quantum, partition, eligible_lanes
            )
            candidates.extend(picked)
            if advance:
                priorities_to_advance.append(priority)
        return candidates, tuple(priorities_to_advance)

    def _pick_partition_round_robin_locked(
        self, present_partitions: set[PartitionKey]
    ) -> PartitionKey | None:
        """Pick the next RR partition without advancing the pointer.

        Stale heads (partitions whose queues are empty) are evicted —
        that's idempotent housekeeping unrelated to selection state.
        The rotation that ages the picked partition is performed at
        ``commit_reservation`` time via ``_advance_partition_round_robin_locked``.
        """
        while self._rr_partition_order:
            head = self._rr_partition_order[0]
            if head in present_partitions:
                return head
            self._rr_partition_order.popleft()
            self._rr_partition_members.discard(head)
        return None

    def _advance_partition_round_robin_locked(self, partition: PartitionKey) -> None:
        """Rotate the RR pointer past ``partition`` (commit-phase mutation)."""
        if not self._rr_partition_order:
            return
        if self._rr_partition_order[0] == partition:
            self._rr_partition_order.rotate(-1)

    def _advance_user_round_robin_locked(self, priority: Priority) -> None:
        """Rotate the per-priority user-level RR pointer (commit-phase mutation)."""
        rr_order = self._rr_user_order[priority]
        if len(rr_order) > 1:
            rr_order.rotate(-1)

    def _priority_queue_size(self, priority: Priority) -> int:
        return sum(len(queue) for queue in self._queues[priority].values())

    def _prune_empty_user_queues_locked(self, priority: Priority) -> None:
        user_queues = self._queues[priority]
        for user_id in list(user_queues.keys()):
            if user_queues[user_id]:
                continue
            del user_queues[user_id]
        rr_order = self._rr_user_order[priority]
        if not rr_order:
            return
        self._rr_user_order[priority] = deque(
            user_id for user_id in rr_order if user_id in user_queues
        )

    def _peek_round_robin_for_partition_locked(
        self,
        priority: Priority,
        limit: int,
        partition: PartitionKey,
        eligible_lanes: set[PartitionLane] | None,
    ) -> tuple[list[WorkflowItem], bool]:
        """Peek the next ``limit`` placeable items for ``partition`` without
        rotating.

        An item in a lane outside ``eligible_lanes`` needs more than the free
        capacity holds, so it is skipped and the quantum fills from work that
        can dispatch. Returns ``(candidates, should_advance)``. ``should_advance``
        is True when the caller's ``commit_reservation`` should rotate this
        priority's user-level RR pointer; rotation is deferred so aborts
        leave the pointer untouched.
        """
        if limit <= 0:
            return [], False
        self._prune_empty_user_queues_locked(priority)
        user_queues = self._queues[priority]
        rr_order = self._rr_user_order[priority]
        if not user_queues or not rr_order:
            return [], False

        (
            principal_id,
            dispatch_token,
            api_credential_digest,
            data_credential_digest,
            optimizer_type,
            hardware_signature,
            *rest,
        ) = partition
        requires_gpu = rest[0] if rest else None
        isolation = rest[1] if len(rest) > 1 else None
        filtered: dict[str, list[WorkflowItem]] = {}
        for user_id in rr_order:
            queue = user_queues.get(user_id)
            if not queue:
                continue
            user_items = [
                item
                for item in queue
                if item.config.principal_id == principal_id
                and item.dispatch_token == dispatch_token
                and item.api_credential_digest == api_credential_digest
                and item.data_credential_digest == data_credential_digest
                and (item.config.optimizer_type or self._default_optimizer_type)
                == optimizer_type
                and _hardware_signature(item.config.hardware_requirements)
                == hardware_signature
                and (requires_gpu is None or item.requires_gpu == requires_gpu)
                and _item_isolation(item) == isolation
                and (
                    eligible_lanes is None
                    or _lane_of(partition, item) in eligible_lanes
                )
            ]
            if user_items:
                filtered[user_id] = user_items

        ordered_users = [user_id for user_id in rr_order if user_id in filtered]
        if not ordered_users:
            return [], False
        local_offsets = {user_id: 0 for user_id in ordered_users}
        candidates: list[WorkflowItem] = []
        while len(candidates) < limit:
            progressed = False
            for user_id in ordered_users:
                items = filtered[user_id]
                idx = local_offsets[user_id]
                if idx >= len(items):
                    continue
                candidates.append(items[idx])
                local_offsets[user_id] = idx + 1
                progressed = True
                if len(candidates) >= limit:
                    break
            if not progressed:
                break

        should_advance = len(rr_order) > 1
        return candidates, should_advance

    def _apply_starvation_policy(
        self,
        candidates: list[WorkflowItem],
        base_batch_ids: list[str],
        batch_size: int,
    ) -> list[str]:
        starved = [
            item for item in candidates if item.miss_count >= self._starvation_limit
        ]
        if not starved:
            return base_batch_ids[:batch_size]

        # Ensure starved workflows are included first.
        selected_ids: list[str] = [
            item.workflow_id for item in sorted(starved, key=lambda i: i.enqueued_at)
        ]

        if len(selected_ids) >= batch_size:
            return selected_ids[:batch_size]

        # Fill remaining slots using base batch order, then candidate order.
        for workflow_id in base_batch_ids:
            if workflow_id not in selected_ids and len(selected_ids) < batch_size:
                selected_ids.append(workflow_id)
        if len(selected_ids) < batch_size:
            for item in candidates:
                if (
                    item.workflow_id not in selected_ids
                    and len(selected_ids) < batch_size
                ):
                    selected_ids.append(item.workflow_id)

        return selected_ids
