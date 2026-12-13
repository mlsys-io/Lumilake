import logging
from dataclasses import replace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from lumilake import envs
from lumilake_server.data_specs import PythonData
from lumilake_server.runtime.capacity import FreeCapacity
from lumilake_server.runtime.job_manager.base import Job, WorkflowItem
from lumilake_server.runtime.job_manager.policies.fifo import FifoSchedulingPolicy
from lumilake_server.runtime.job_manager.priority_queue import PriorityJobManager
from lumilake_server.runtime.optimizer.base import BaseOptimizer
from lumilake_server.runtime.protocol import (
    HardwareRequirements,
    LumilakeRequestConfig,
    Priority,
)
from lumilake_server.runtime.request import WorkflowSliceMeta
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp
from lumilake_server.runtime.server import LumilakeServer
from tests.support.data_specs import runtime_op
from tests.support.runtime_graphs import build_dummy_runtime_graph
from tests.support.worker_profiles import worker_profile


def _slice_meta(graph_name: str) -> WorkflowSliceMeta:
    return WorkflowSliceMeta(
        public_graph_name=graph_name,
        slice_index=0,
        slice_start=0,
        slice_length=1,
        total_length=1,
        template_hash=f"hash-{graph_name}",
        varying_input_keys=(),
    )


def _primary_priority() -> Priority:
    return next(iter(Priority))


def _priority_quantums(primary: int) -> dict[Priority, int]:
    quantums = {priority: 0 for priority in Priority}
    quantums[_primary_priority()] = primary
    return quantums


def _build_job(
    request_id: str,
    graph_name: str,
    user_id: str | None = None,
    priority: Priority | None = None,
    principal_id: str = "p",
    dispatch_token: str | None = None,
    api_credential_digest: str | None = None,
    optimizer_type: str | None = None,
    hardware_requirements: HardwareRequirements | None = None,
    requires_gpu: dict[str, bool] | None = None,
    data_credential_digest: str | None = None,
    store: bool = False,
    reuse: bool = False,
    chain_round: int = 0,
    chain_id: str | None = None,
) -> Job:
    runtime_graph = build_dummy_runtime_graph(graph_name)
    owner = request_id if user_id is None else user_id
    selected_priority = _primary_priority() if priority is None else priority
    return Job(
        request_id=request_id,
        runtime_graphs={graph_name: runtime_graph},
        data_profile_graphs={graph_name: runtime_graph},
        dsl_graphs={graph_name: cast(Any, object())},
        workflow_slices={graph_name: _slice_meta(graph_name)},
        config=LumilakeRequestConfig(
            priority=selected_priority,
            user_id=owner,
            principal_id=principal_id,
            optimizer_type=optimizer_type,
            hardware_requirements=hardware_requirements,
            store=store,
            reuse=reuse,
            chain_round=chain_round,
            chain_id=chain_id,
        ),
        dispatch_token=dispatch_token,
        api_credential_digest=api_credential_digest,
        data_credential_digest=data_credential_digest,
        requires_gpu=requires_gpu or {},
    )


def _build_multi_graph_job(
    request_id: str,
    graph_names: list[str],
    user_id: str | None = None,
    priority: Priority | None = None,
    principal_id: str = "p",
) -> Job:
    runtime_graphs = {name: build_dummy_runtime_graph(name) for name in graph_names}
    owner = request_id if user_id is None else user_id
    selected_priority = _primary_priority() if priority is None else priority
    return Job(
        request_id=request_id,
        runtime_graphs=runtime_graphs,
        data_profile_graphs=runtime_graphs,
        dsl_graphs={name: cast(Any, object()) for name in graph_names},
        workflow_slices={name: _slice_meta(name) for name in graph_names},
        config=LumilakeRequestConfig(
            priority=selected_priority, user_id=owner, principal_id=principal_id
        ),
    )


@pytest.mark.asyncio
async def test_select_batch_can_mix_multiple_requests() -> None:
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )

    await manager.enqueue(_build_job("req-a", "graph-a"))
    await manager.enqueue(_build_job("req-b", "graph-b"))

    batch = await manager.select_batch(2)

    assert batch is not None
    assert len(batch.workflows) == 2
    assert {item.request_id for item in batch.workflows} == {"req-a", "req-b"}


@pytest.mark.asyncio
async def test_select_batch_round_robin_fairness_across_same_priority_requests() -> (
    None
):
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )

    await manager.enqueue(_build_multi_graph_job("req-a", ["a-1", "a-2"]))
    await manager.enqueue(_build_multi_graph_job("req-b", ["b-1", "b-2"]))

    batch = await manager.select_batch(2)
    assert batch is not None
    assert len(batch.workflows) == 2
    assert {item.request_id for item in batch.workflows} == {"req-a", "req-b"}


@pytest.mark.asyncio
async def test_select_batch_round_robin_fairness_across_users() -> None:
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )

    await manager.enqueue(
        _build_multi_graph_job("req-a", ["a-1", "a-2"], user_id="user-a")
    )
    await manager.enqueue(_build_job("req-b", "b-1", user_id="user-b"))

    batch = await manager.select_batch(2)
    assert batch is not None
    assert len(batch.workflows) == 2
    assert {item.config.user_id for item in batch.workflows} == {"user-a", "user-b"}


@pytest.mark.asyncio
async def test_select_batch_partitions_by_principal_id() -> None:
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )

    await manager.enqueue(_build_job("req-a", "graph-a", principal_id="p-1"))
    await manager.enqueue(_build_job("req-b", "graph-b", principal_id="p-2"))

    first = await manager.select_batch(2)
    assert first is not None
    assert {item.config.principal_id for item in first.workflows} == {
        first.workflows[0].config.principal_id
    }
    selected_in_first = {item.workflow_id for item in first.workflows}

    second = await manager.select_batch(2)
    assert second is not None
    selected_in_second = {item.workflow_id for item in second.workflows}
    assert selected_in_first.isdisjoint(selected_in_second)
    assert {item.config.principal_id for item in second.workflows} == {
        second.workflows[0].config.principal_id
    }
    assert (
        first.workflows[0].config.principal_id
        != second.workflows[0].config.principal_id
    )


@pytest.mark.asyncio
async def test_reuse_jobs_at_different_chain_rounds_take_different_batches() -> None:
    """Two reusing jobs of one chain at different rounds land in separate batches."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )

    await manager.enqueue(
        _build_job("req-a", "graph-a", store=True, reuse=True, chain_id="chain")
    )
    await manager.enqueue(
        _build_job(
            "req-b", "graph-b", store=True, reuse=True, chain_id="chain", chain_round=1
        )
    )

    first = await manager.select_batch(2)
    second = await manager.select_batch(2)
    assert first is not None and second is not None
    assert {item.workflow_id for item in first.workflows}.isdisjoint(
        {item.workflow_id for item in second.workflows}
    )
    assert len(first.workflows) == 1 and len(second.workflows) == 1


@pytest.mark.asyncio
async def test_reseed_orders_partitions_that_differ_only_in_hardware() -> None:
    """The round-robin reseed sorts present partitions; a partition that sets
    hardware must sort beside one that sets none, not raise on ``None``."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )
    await manager.enqueue(
        _build_job(
            "req-a", "graph-a", hardware_requirements=HardwareRequirements(cpu=4)
        )
    )
    await manager.enqueue(_build_job("req-b", "graph-b"))
    # Empty the deque so the next pick misses and the reseed sorts the two.
    manager._rr_partition_order.clear()
    manager._rr_partition_members.clear()

    batch = await manager.select_batch(2)
    assert batch is not None


@pytest.mark.asyncio
async def test_select_batch_partitions_same_principal_by_dispatch_token() -> None:
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )

    await manager.enqueue(
        _build_job("req-a", "graph-a", principal_id="p-1", dispatch_token="tok-old")
    )
    await manager.enqueue(
        _build_job("req-b", "graph-b", principal_id="p-1", dispatch_token="tok-new")
    )

    first = await manager.select_batch(2)
    assert first is not None
    assert len({item.dispatch_token for item in first.workflows}) == 1

    second = await manager.select_batch(2)
    assert second is not None
    assert len({item.dispatch_token for item in second.workflows}) == 1

    assert first.workflows[0].dispatch_token != second.workflows[0].dispatch_token
    assert {first.workflows[0].dispatch_token, second.workflows[0].dispatch_token} == {
        "tok-old",
        "tok-new",
    }


@pytest.mark.asyncio
async def test_select_batch_partitions_same_principal_by_data_credential() -> None:
    """Two lum.id/data jobs from the same principal+token with DIFFERENT data
    credentials must land in separate batches: ``_resolve_data_credentials``
    applies one credential per batch, so mixing them would let job B's data
    steps read with job A's job-scoped token."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )
    for request_id, digest in (("req-a", "data-a"), ("req-b", "data-b")):
        await manager.enqueue(
            _build_job(
                request_id,
                f"graph-{request_id}",
                principal_id="p-1",
                dispatch_token="tok-shared",
                data_credential_digest=digest,
            )
        )

    first = await manager.select_batch(2)
    second = await manager.select_batch(2)
    assert first is not None and second is not None
    assert len({item.data_credential_digest for item in first.workflows}) == 1
    assert len({item.data_credential_digest for item in second.workflows}) == 1
    assert (
        first.workflows[0].data_credential_digest
        != second.workflows[0].data_credential_digest
    )


@pytest.mark.asyncio
async def test_select_batch_partitions_same_principal_by_api_credential() -> None:
    """Two jobs from the same principal+token with DIFFERENT API credentials must
    land in separate batches — otherwise a batch could mix jobs whose caller
    supplied different ``config.api.authorization`` values, and
    ``_resolve_api_credentials`` would pick one credential for the whole batch,
    leaking job A's secret to job B's endpoint."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )

    await manager.enqueue(
        _build_job(
            "req-a",
            "graph-a",
            principal_id="p-1",
            dispatch_token="tok-shared",
            api_credential_digest="cred-a",
        )
    )
    await manager.enqueue(
        _build_job(
            "req-b",
            "graph-b",
            principal_id="p-1",
            dispatch_token="tok-shared",
            api_credential_digest="cred-b",
        )
    )

    first = await manager.select_batch(2)
    assert first is not None
    assert len({item.api_credential_digest for item in first.workflows}) == 1

    second = await manager.select_batch(2)
    assert second is not None
    assert len({item.api_credential_digest for item in second.workflows}) == 1

    assert (
        first.workflows[0].api_credential_digest
        != second.workflows[0].api_credential_digest
    )
    assert {
        first.workflows[0].api_credential_digest,
        second.workflows[0].api_credential_digest,
    } == {"cred-a", "cred-b"}


@pytest.mark.asyncio
async def test_select_batch_cobatches_same_principal_same_api_credential() -> None:
    """Two jobs from the same principal+token with the SAME API credential must
    share a batch — the digest is part of the partition key, so identical
    credentials co-batch just like identical dispatch tokens."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )

    await manager.enqueue(
        _build_job(
            "req-a",
            "graph-a",
            principal_id="p-1",
            dispatch_token="tok-shared",
            api_credential_digest="cred-same",
        )
    )
    await manager.enqueue(
        _build_job(
            "req-b",
            "graph-b",
            principal_id="p-1",
            dispatch_token="tok-shared",
            api_credential_digest="cred-same",
        )
    )

    batch = await manager.select_batch(2)
    assert batch is not None
    assert len(batch.workflows) == 2
    assert {item.request_id for item in batch.workflows} == {"req-a", "req-b"}
    assert {item.api_credential_digest for item in batch.workflows} == {"cred-same"}


@pytest.mark.asyncio
async def test_select_batch_fills_to_size_within_anchor_principal() -> None:
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(6),
    )

    # Three principals, six workflows each.
    for principal in ("p-1", "p-2", "p-3"):
        for index in range(6):
            await manager.enqueue(
                _build_job(
                    f"req-{principal}-{index}",
                    f"g-{principal}-{index}",
                    principal_id=principal,
                )
            )

    batch = await manager.select_batch(4)
    assert batch is not None
    assert len(batch.workflows) == 4
    assert len({item.config.principal_id for item in batch.workflows}) == 1


@pytest.mark.asyncio
async def test_select_batch_round_robins_across_principals() -> None:
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )

    await manager.enqueue(_build_job("req-a", "graph-a", principal_id="p-1"))
    await manager.enqueue(_build_job("req-b", "graph-b", principal_id="p-2"))
    await manager.enqueue(_build_job("req-c", "graph-c", principal_id="p-3"))

    chosen: list[str] = []
    for _ in range(3):
        batch = await manager.select_batch(1)
        assert batch is not None
        assert len({item.config.principal_id for item in batch.workflows}) == 1
        chosen.append(batch.workflows[0].config.principal_id)

    assert sorted(chosen) == ["p-1", "p-2", "p-3"]


@pytest.mark.asyncio
async def test_starvation_override_allows_low_priority_progress() -> None:
    quantums = {priority: 0 for priority in Priority}
    quantums[Priority.HIGH] = 8
    quantums[Priority.LOW] = 1
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=quantums,
        starvation_limit=2,
    )

    await manager.enqueue(
        _build_job(
            "req-low",
            "l-1",
            user_id="user-low",
            priority=Priority.LOW,
        )
    )

    def _prefer_high(
        runtime_graphs: dict[str, RuntimeGraph],
        _enqueued_at: dict[str, float],
        _batch_size: int,
        **_kwargs: Any,
    ) -> list[str]:
        for workflow_id in runtime_graphs:
            if manager.get_workflow(workflow_id).config.priority == Priority.HIGH:
                return [workflow_id]
        return [next(iter(runtime_graphs))]

    selected_priorities: list[Priority] = []
    with patch(
        "lumilake_server.runtime.job_manager.policies.default.select_affinity_batch_ids",
        side_effect=_prefer_high,
    ):
        for round_idx in range(3):
            await manager.enqueue(
                _build_job(
                    f"req-high-{round_idx}",
                    f"h-{round_idx}",
                    user_id="user-high",
                    priority=Priority.HIGH,
                )
            )
            batch = await manager.select_batch(1)
            assert batch is not None
            selected_priorities.append(batch.workflows[0].config.priority)

    assert selected_priorities[0] == Priority.HIGH
    assert selected_priorities[1] == Priority.HIGH
    assert selected_priorities[2] == Priority.LOW


@pytest.mark.asyncio
async def test_starved_ids_are_pinned_for_affinity_selection() -> None:
    quantums = {priority: 0 for priority in Priority}
    quantums[Priority.HIGH] = 1
    quantums[Priority.LOW] = 1
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=quantums,
        starvation_limit=2,
    )

    await manager.enqueue(
        _build_job(
            "req-high",
            "h-1",
            user_id="user-high",
            priority=Priority.HIGH,
        )
    )
    low_items = await manager.enqueue(
        _build_job(
            "req-low",
            "l-1",
            user_id="user-low",
            priority=Priority.LOW,
        )
    )
    low_items[0].miss_count = 2

    captured: dict[str, list[str]] = {}

    def _capture_pins(
        runtime_graphs: dict[str, RuntimeGraph],
        _enqueued_at: dict[str, float],
        _batch_size: int,
        *,
        pinned_ids: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        captured["pinned_ids"] = [] if pinned_ids is None else list(pinned_ids)
        return [next(iter(runtime_graphs))]

    with patch(
        "lumilake_server.runtime.job_manager.priority_queue.select_affinity_batch_ids",
        side_effect=_capture_pins,
    ):
        batch = await manager.select_batch(1)
        assert batch is not None

    assert low_items[0].workflow_id in captured["pinned_ids"]
    assert batch.workflows[0].workflow_id == low_items[0].workflow_id


class _RecordingFifo(FifoSchedulingPolicy):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[list[str], int]] = []

    def select_batch(
        self, candidates: list[WorkflowItem], batch_size: int
    ) -> list[str]:
        self.calls.append((sorted(item.workflow_id for item in candidates), batch_size))
        return super().select_batch(candidates, batch_size)


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["fifo", "default"])
async def test_starved_candidate_uses_starvation_path_not_policy(policy: str) -> None:
    quantums = {priority: 0 for priority in Priority}
    quantums[Priority.HIGH] = 2
    quantums[Priority.LOW] = 1
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=quantums,
        starvation_limit=2,
        policy=policy,
    )
    recorder = _RecordingFifo()
    manager._policy_impl = recorder

    await manager.enqueue(
        _build_job(
            "req-high",
            "h-1",
            user_id="user-high",
            priority=Priority.HIGH,
        )
    )
    await manager.enqueue(
        _build_job(
            "req-high-2",
            "h-2",
            user_id="user-high",
            priority=Priority.HIGH,
        )
    )
    (low_item,) = await manager.enqueue(
        _build_job(
            "req-low",
            "l-1",
            user_id="user-low",
            priority=Priority.LOW,
        )
    )
    low_item.miss_count = 2

    captured: dict[str, list[str]] = {}

    def _pinned_first(
        runtime_graphs: dict[str, RuntimeGraph],
        _enqueued_at: dict[str, float],
        _batch_size: int,
        *,
        pinned_ids: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        captured["pinned_ids"] = [] if pinned_ids is None else list(pinned_ids)
        pinned = [] if pinned_ids is None else list(pinned_ids)
        return pinned + [wid for wid in runtime_graphs if wid not in pinned]

    with patch(
        "lumilake_server.runtime.job_manager.priority_queue.select_affinity_batch_ids",
        side_effect=_pinned_first,
    ):
        batch = await manager.select_batch(2)
        assert batch is not None

    # The starved item is pinned and goes first; the policy is not consulted.
    assert low_item.workflow_id in captured["pinned_ids"]
    assert batch.workflows[0].workflow_id == low_item.workflow_id
    assert len(batch.workflows) == 2
    assert recorder.calls == []


@pytest.mark.asyncio
async def test_fifo_without_starved_candidate_skips_affinity() -> None:
    quantums = {priority: 0 for priority in Priority}
    quantums[Priority.HIGH] = 2
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=quantums,
        starvation_limit=2,
        policy="fifo",
    )

    await manager.enqueue(_build_job("req-a", "graph-a", user_id="user-a"))
    await manager.enqueue(_build_job("req-b", "graph-b", user_id="user-b"))

    with patch(
        "lumilake_server.runtime.job_manager.priority_queue.select_affinity_batch_ids",
        side_effect=AssertionError("select_affinity_batch_ids should not be called"),
    ):
        batch = await manager.select_batch(2)
        assert batch is not None
        assert {item.request_id for item in batch.workflows} == {"req-a", "req-b"}


@pytest.mark.asyncio
async def test_multi_tenant_case_07_priority_with_starvation_progression() -> None:
    quantums = {priority: 0 for priority in Priority}
    # One visible candidate per priority per round keeps medium slices moving while
    # allowing low slices to accumulate misses and trigger starvation relief.
    quantums[Priority.MEDIUM] = 1
    quantums[Priority.LOW] = 1
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=quantums,
        starvation_limit=3,
    )

    medium_graphs = [f"07A-text-analysis__slice_{idx}" for idx in range(10)]
    low_graphs = [f"07B-ETL__slice_{idx}" for idx in range(6)]
    await manager.enqueue(
        _build_multi_graph_job(
            "req-07-medium",
            medium_graphs,
            user_id="user8",
            priority=Priority.MEDIUM,
        )
    )
    await manager.enqueue(
        _build_multi_graph_job(
            "req-07-low",
            low_graphs,
            user_id="user4",
            priority=Priority.LOW,
        )
    )

    priority_rank = {
        Priority.HIGH: 0,
        Priority.MEDIUM: 1,
        Priority.LOW: 2,
    }

    def _prefer_higher_priority(
        runtime_graphs: dict[str, RuntimeGraph],
        _enqueued_at: dict[str, float],
        _batch_size: int,
        **_kwargs: Any,
    ) -> list[str]:
        selected = min(
            runtime_graphs,
            key=lambda workflow_id: priority_rank[
                manager.get_workflow(workflow_id).config.priority
            ],
        )
        return [selected]

    picked_priorities: list[Priority] = []
    with (
        patch(
            "lumilake_server.runtime.job_manager.policies.default.select_affinity_batch_ids",
            side_effect=_prefer_higher_priority,
        ),
        patch(
            "lumilake_server.runtime.job_manager.priority_queue.select_affinity_batch_ids",
            side_effect=_prefer_higher_priority,
        ),
    ):
        while await manager.has_work():
            batch = await manager.select_batch(1)
            assert batch is not None
            picked_priorities.append(batch.workflows[0].config.priority)

    assert len(picked_priorities) == len(medium_graphs) + len(low_graphs)
    last_medium_idx = max(
        idx
        for idx, priority in enumerate(picked_priorities)
        if priority == Priority.MEDIUM
    )
    assert all(
        priority == Priority.LOW
        for priority in picked_priorities[last_medium_idx + 1 :]
    )

    before_medium_finishes = picked_priorities[: last_medium_idx + 1]
    low_indices_before_finish = [
        idx
        for idx, priority in enumerate(before_medium_finishes)
        if priority == Priority.LOW
    ]
    assert len(low_indices_before_finish) >= 2
    assert low_indices_before_finish[0] <= 3
    assert all(
        low_indices_before_finish[idx] - low_indices_before_finish[idx - 1] <= 4
        for idx in range(1, len(low_indices_before_finish))
    )
    assert before_medium_finishes.count(Priority.MEDIUM) > before_medium_finishes.count(
        Priority.LOW
    )


@pytest.mark.asyncio
async def test_multi_tenant_case_08_two_jobs_can_share_one_batch() -> None:
    quantums = {priority: 0 for priority in Priority}
    quantums[Priority.MEDIUM] = 8
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=quantums,
    )

    await manager.enqueue(
        _build_job(
            "req-08-social",
            "08A-text-analysis",
            user_id="user8",
            priority=Priority.MEDIUM,
        )
    )
    await manager.enqueue(
        _build_job(
            "req-08-trading",
            "08B-multi-modal-analysis",
            user_id="user4",
            priority=Priority.MEDIUM,
        )
    )

    def _prefer_single_id(
        runtime_graphs: dict[str, RuntimeGraph],
        _enqueued_at: dict[str, float],
        _batch_size: int,
        **_kwargs: Any,
    ) -> list[str]:
        return [next(iter(runtime_graphs))]

    with patch(
        "lumilake_server.runtime.job_manager.policies.default.select_affinity_batch_ids",
        side_effect=_prefer_single_id,
    ):
        batch = await manager.select_batch(2)

    assert batch is not None
    assert len(batch.workflows) == 2
    assert {item.request_id for item in batch.workflows} == {
        "req-08-social",
        "req-08-trading",
    }
    assert {item.config.user_id for item in batch.workflows} == {"user8", "user4"}


@pytest.mark.asyncio
async def test_mixed_optimizer_types_split_into_separate_batches() -> None:
    """Two requests from the same principal+token with DIFFERENT optimizer types
    must land in separate batches.  Under the pre-fix code both requests shared
    the same (principal_id, dispatch_token) partition key, so select_batch would
    have returned them together and silently routed both to whichever optimizer
    appeared first in the batch — a security leak for remote optimizer types."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        default_optimizer_type="halo",
    )

    await manager.enqueue(
        _build_job(
            "req-halo",
            "graph-halo",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            optimizer_type="halo",
        )
    )
    await manager.enqueue(
        _build_job(
            "req-topo",
            "graph-topo",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            optimizer_type="topological-sort",
        )
    )

    first = await manager.select_batch(2)
    assert first is not None
    # The batch must be homogeneous: all items share one optimizer_type.
    first_optimizers = {item.config.optimizer_type for item in first.workflows}
    assert len(first_optimizers) == 1

    second = await manager.select_batch(2)
    assert second is not None
    second_optimizers = {item.config.optimizer_type for item in second.workflows}
    assert len(second_optimizers) == 1

    # The two batches carry distinct optimizer types.
    assert first_optimizers != second_optimizers
    assert first_optimizers | second_optimizers == {"halo", "topological-sort"}


@pytest.mark.asyncio
async def test_none_optimizer_cobatches_with_explicit_default() -> None:
    """A request with optimizer=None and one with optimizer=<default> are
    semantically equivalent and must co-batch (None is normalized to the server
    default before partitioning).  This verifies the normalization choice:
    keeping them together avoids an unnecessary partition split for the common
    case where the per-job override happens to match the server default."""
    default = "halo"
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        default_optimizer_type=default,
    )

    await manager.enqueue(
        _build_job(
            "req-none",
            "graph-none",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            optimizer_type=None,
        )
    )
    await manager.enqueue(
        _build_job(
            "req-explicit",
            "graph-explicit",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            optimizer_type=default,
        )
    )

    batch = await manager.select_batch(2)
    assert batch is not None
    # Both requests must appear in a single batch because they resolve to the
    # same effective optimizer type after None-normalization.
    assert len(batch.workflows) == 2
    assert {item.request_id for item in batch.workflows} == {"req-none", "req-explicit"}


@pytest.mark.asyncio
async def test_reserve_then_abort_does_not_drift_user_rr_pointer() -> None:
    """Aborting a reservation must leave the user-level RR pointer untouched.

    Directly inspects ``_rr_user_order`` before/after an abort cycle and
    also asserts that two consecutive ``reserve+abort`` calls with
    ``batch_size=1`` return the same single item — both would break if
    ``reserve_batch`` rotated the user-RR pointer on the peek path.
    """
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )
    primary = _primary_priority()

    await manager.enqueue(_build_job("req-a", "graph-a", user_id="user-a"))
    await manager.enqueue(_build_job("req-b", "graph-b", user_id="user-b"))
    await manager.enqueue(_build_job("req-c", "graph-c", user_id="user-c"))

    order_before = list(manager._rr_user_order[primary])

    first = await manager.reserve_batch(1)
    assert first is not None
    first_ids = [item.workflow_id for item in first.selection.workflows]
    await manager.abort_reservation(first)

    order_after_abort = list(manager._rr_user_order[primary])
    assert order_after_abort == order_before

    second = await manager.reserve_batch(1)
    assert second is not None
    second_ids = [item.workflow_id for item in second.selection.workflows]
    await manager.abort_reservation(second)

    assert order_before == list(manager._rr_user_order[primary])
    assert first_ids == second_ids


@pytest.mark.asyncio
async def test_commit_reservation_rejects_stale_after_abort() -> None:
    """``commit_reservation`` raises if the reservation was already aborted."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )
    await manager.enqueue(_build_job("req-a", "graph-a", user_id="user-a"))

    first = await manager.reserve_batch(1)
    assert first is not None
    await manager.abort_reservation(first)

    with pytest.raises(RuntimeError, match="active"):
        await manager.commit_reservation(first)


@pytest.mark.asyncio
async def test_abort_reservation_rejects_stale_after_commit() -> None:
    """``abort_reservation`` raises if the reservation was already committed."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
    )
    await manager.enqueue(_build_job("req-a", "graph-a", user_id="user-a"))

    first = await manager.reserve_batch(1)
    assert first is not None
    await manager.commit_reservation(first)

    with pytest.raises(RuntimeError, match="active"):
        await manager.abort_reservation(first)


@pytest.mark.asyncio
async def test_commit_reservation_retains_nonempty_partition() -> None:
    """After committing a batch that drains only part of a partition, the
    partition must remain in ``_rr_partition_members`` and
    ``_rr_partition_order`` so the cross-partition round-robin can rotate it
    rather than relying on the fallback reseed every round.
    """
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(1),
        default_optimizer_type="halo",
    )

    await manager.enqueue(
        _build_job(
            "req-1",
            "graph-1",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            hardware_requirements=HardwareRequirements(cpu=4, memory="8Gi"),
        )
    )
    await manager.enqueue(
        _build_job(
            "req-2",
            "graph-2",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            hardware_requirements=HardwareRequirements(cpu=4, memory="8Gi"),
        )
    )

    members_before = set(manager._rr_partition_members)
    order_before = list(manager._rr_partition_order)
    assert len(members_before) == 1
    partition = next(iter(members_before))

    reservation = await manager.reserve_batch(1)
    assert reservation is not None
    await manager.commit_reservation(reservation)

    assert partition in manager._rr_partition_members
    assert partition in manager._rr_partition_order
    assert set(manager._rr_partition_members) == members_before
    assert list(manager._rr_partition_order) == order_before


@pytest.mark.asyncio
async def test_mixed_hardware_requirements_split_into_separate_batches() -> None:
    """Two requests from the same principal+token+optimizer with DIFFERENT
    hardware requirements must land in separate batches — a FlowMesh task
    spec carries one hardware tuple, so any mix would have to be split anyway.
    """
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        default_optimizer_type="halo",
    )

    await manager.enqueue(
        _build_job(
            "req-small",
            "graph-small",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            hardware_requirements=HardwareRequirements(cpu=4, memory="8Gi"),
        )
    )
    await manager.enqueue(
        _build_job(
            "req-big",
            "graph-big",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            hardware_requirements=HardwareRequirements(cpu=32, memory="128Gi"),
        )
    )

    first = await manager.select_batch(2)
    assert first is not None
    first_specs = {item.config.hardware_requirements for item in first.workflows}
    assert len(first_specs) == 1

    second = await manager.select_batch(2)
    assert second is not None
    second_specs = {item.config.hardware_requirements for item in second.workflows}
    assert len(second_specs) == 1

    assert first_specs != second_specs


@pytest.mark.asyncio
async def test_jobs_without_hardware_override_cobatch() -> None:
    """Two requests that both rely on env defaults (hardware_requirements=None)
    must co-batch — otherwise the partition split would be a regression on the
    common case where no one passes ``--cpu`` / ``--memory``."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        default_optimizer_type="halo",
    )

    await manager.enqueue(
        _build_job(
            "req-1",
            "graph-1",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            hardware_requirements=None,
        )
    )
    await manager.enqueue(
        _build_job(
            "req-2",
            "graph-2",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            hardware_requirements=None,
        )
    )

    batch = await manager.select_batch(2)
    assert batch is not None
    assert len(batch.workflows) == 2
    assert {item.request_id for item in batch.workflows} == {"req-1", "req-2"}


def test_standalone_job_config_has_no_chain_lineage() -> None:
    """A non-dynamic job's config carries no chain lineage: ``chain_id`` is
    ``None`` and ``chain_round`` defaults to zero."""
    job = _build_job("req-standalone", "graph-1")
    assert job.config.chain_id is None
    assert job.config.chain_round == 0


def test_chain_round_rejects_negative_values() -> None:
    """``chain_round`` is zero-based and must not go negative."""
    with pytest.raises(ValueError):
        LumilakeRequestConfig(
            user_id="u",
            principal_id="p",
            chain_round=-1,
        )


def _free_capacity(
    cpu: tuple[str, ...] = (),
    gpu: tuple[str, ...] = (),
    profiles: dict[str, Any] | None = None,
) -> FreeCapacity:
    return FreeCapacity(
        cpu_worker_ids=cpu,
        gpu_worker_ids=gpu,
        profiles=profiles or {},
    )


@pytest.mark.asyncio
async def test_permanently_unsatisfiable_reports_unplaceable_partition() -> None:
    """A partition no worker can ever satisfy is reported so the scheduler can
    fail it loudly, while a satisfiable partition is left alone."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        unsatisfiable_dwell_observations=1,
        unsatisfiable_dwell_seconds=0,
    )
    # GPU-requiring partition: no GPU worker exists anywhere.
    await manager.enqueue(
        _build_job(
            "req-gpu",
            "graph-gpu",
            hardware_requirements=HardwareRequirements(gpu=1),
            requires_gpu={"graph-gpu": True},
        )
    )
    # CPU-only partition: satisfiable by the CPU worker.
    await manager.enqueue(_build_job("req-cpu", "graph-cpu"))

    doomed = await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",)))

    assert [item.request_id for item in doomed] == ["req-gpu"]


def _as_python_job(job: Job, memory_mb: int | None = None) -> Job:
    graphs = {
        name: RuntimeGraph(
            nodes={
                node_id: op.model_copy(
                    update={
                        "task_type": "python",
                        "data_spec": PythonData(memory_mb=memory_mb),
                    }
                )
                for node_id, op in graph.nodes.items()
            },
            node_order=graph.node_order,
            output_node_map=graph.output_node_map,
        )
        for name, graph in job.runtime_graphs.items()
    }
    return replace(job, runtime_graphs=graphs, data_profile_graphs=graphs)


@pytest.mark.asyncio
async def test_permanently_unsatisfiable_holds_python_steps_to_session_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A python step that needs more memory than every worker's session cap is
    reported, while non-python work and a python step that fits are not."""
    monkeypatch.setattr(envs, "HARDWARE_MEMORY_REQUIREMENT", "16Gi")
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        unsatisfiable_dwell_observations=1,
        unsatisfiable_dwell_seconds=0,
        worker_meets_hardware=LumilakeServer._worker_meets_hardware,
    )
    await manager.enqueue(_as_python_job(_build_job("req-python", "graph-python")))
    await manager.enqueue(
        _as_python_job(_build_job("req-small", "graph-small"), memory_mb=8192)
    )
    await manager.enqueue(_build_job("req-inference", "graph-inference"))
    capacity = _free_capacity(
        cpu=("cpu-0",),
        profiles={
            "cpu-0": worker_profile(
                cpu_cores=32,
                memory_total_bytes=29 * 1024**3,
                max_session_memory_bytes=12 * 1024**3,
            )
        },
    )

    doomed = await manager.permanently_unsatisfiable(capacity)

    assert [item.request_id for item in doomed] == ["req-python"]


@pytest.mark.asyncio
async def test_reserve_batch_skips_python_steps_no_worker_can_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A python step over every worker's session cap is not batched with the
    placeable work of its partition, which still dispatches even when the queue
    ahead of it holds more unplaceable steps than one quantum."""
    monkeypatch.setattr(envs, "HARDWARE_MEMORY_REQUIREMENT", "16Gi")
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        worker_meets_hardware=LumilakeServer._worker_meets_hardware,
    )
    for index in range(9):
        await manager.enqueue(
            _as_python_job(_build_job(f"req-python-{index}", f"graph-{index}"))
        )
    await manager.enqueue(
        _as_python_job(_build_job("req-small", "graph-small"), memory_mb=8192)
    )
    capacity = _free_capacity(
        cpu=("cpu-0",),
        profiles={
            "cpu-0": worker_profile(
                cpu_cores=32,
                memory_total_bytes=29 * 1024**3,
                max_session_memory_bytes=12 * 1024**3,
            )
        },
    )

    reservation = await manager.reserve_batch(2, capacity=capacity)

    assert reservation is not None
    assert [item.request_id for item in reservation.selection.workflows] == [
        "req-small"
    ]


@pytest.mark.asyncio
async def test_permanently_unsatisfiable_empty_when_total_capacity_satisfies() -> None:
    """When total cluster capacity can satisfy every partition, nothing is
    reported as permanently unsatisfiable."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        unsatisfiable_dwell_observations=1,
        unsatisfiable_dwell_seconds=0,
    )
    await manager.enqueue(
        _build_job(
            "req-gpu",
            "graph-gpu",
            hardware_requirements=HardwareRequirements(gpu=1),
        )
    )

    doomed = await manager.permanently_unsatisfiable(
        _free_capacity(cpu=("cpu-0",), gpu=("gpu-0",))
    )

    assert doomed == []


@pytest.mark.asyncio
async def test_permanently_unsatisfiable_ignores_busy_workers() -> None:
    """A partition that is satisfiable by a busy worker is NOT permanently
    unsatisfiable — it is transiently blocked and must wait, not fail."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        unsatisfiable_dwell_observations=1,
        unsatisfiable_dwell_seconds=0,
    )
    await manager.enqueue(
        _build_job(
            "req-gpu",
            "graph-gpu",
            hardware_requirements=HardwareRequirements(gpu=1),
        )
    )

    # Total capacity includes the GPU worker (busy or idle); the partition can
    # run once it frees, so it must not be reported as permanently unsatisfiable.
    doomed = await manager.permanently_unsatisfiable(
        _free_capacity(cpu=("cpu-0",), gpu=("gpu-0",))
    )

    assert doomed == []


@pytest.mark.asyncio
async def test_permanently_unsatisfiable_requires_dwell() -> None:
    """A partition must be observed unsatisfiable across the dwell before it is
    failed, so a transient fleet blip is not mistaken for an impossible
    requirement."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        unsatisfiable_dwell_observations=3,
        unsatisfiable_dwell_seconds=0,
    )
    await manager.enqueue(
        _build_job(
            "req-gpu",
            "graph-gpu",
            hardware_requirements=HardwareRequirements(gpu=1),
            requires_gpu={"graph-gpu": True},
        )
    )

    # First two observations: GPU worker missing, so unsatisfiable — but the
    # dwell has not elapsed, so nothing is reported yet.
    assert await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",))) == []
    assert await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",))) == []

    # Third consecutive observation: dwell elapsed, partition is failed.
    doomed = await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",)))
    assert [item.request_id for item in doomed] == ["req-gpu"]


@pytest.mark.asyncio
async def test_permanently_unsatisfiable_requires_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partition unsatisfiable across many rapid observations within the
    dwell window must NOT be failed — the observation count alone is not a
    dwell in time, and only elapsed time survives a fleet blip."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        unsatisfiable_dwell_observations=1,
        unsatisfiable_dwell_seconds=30,
    )
    await manager.enqueue(
        _build_job(
            "req-gpu",
            "graph-gpu",
            hardware_requirements=HardwareRequirements(gpu=1),
            requires_gpu={"graph-gpu": True},
        )
    )

    clock = 0.0

    def _fake_monotonic() -> float:
        return clock

    monkeypatch.setattr(
        "lumilake_server.runtime.job_manager.priority_queue.time.monotonic",
        _fake_monotonic,
    )

    # Many rapid observations all within the 30s dwell window: the count is
    # satisfied immediately, but the elapsed time has not, so nothing fails.
    for _ in range(10):
        assert (
            await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",)))
            == []
        )

    # Once the dwell window has elapsed, the partition is failed.
    clock = 31.0
    doomed = await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",)))
    assert [item.request_id for item in doomed] == ["req-gpu"]


@pytest.mark.asyncio
async def test_permanently_unsatisfiable_resets_streak_on_recovery() -> None:
    """A partition unsatisfiable in one observation but satisfiable in the next
    must NOT be failed — a transient blip must not become permanent loss."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        unsatisfiable_dwell_observations=3,
        unsatisfiable_dwell_seconds=0,
    )
    await manager.enqueue(
        _build_job(
            "req-gpu",
            "graph-gpu",
            hardware_requirements=HardwareRequirements(gpu=1),
            requires_gpu={"graph-gpu": True},
        )
    )

    # One unsatisfiable observation (GPU worker briefly deregistered).
    assert await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",))) == []

    # Next observation: GPU worker is back, partition is satisfiable again.
    assert (
        await manager.permanently_unsatisfiable(
            _free_capacity(cpu=("cpu-0",), gpu=("gpu-0",))
        )
        == []
    )

    # Even after more unsatisfiable observations, the streak was reset by the
    # recovery, so the partition must not be failed until the dwell re-elapses.
    assert await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",))) == []
    assert await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",))) == []
    doomed = await manager.permanently_unsatisfiable(_free_capacity(cpu=("cpu-0",)))
    assert [item.request_id for item in doomed] == ["req-gpu"]


def _item_by_request_id(manager: PriorityJobManager, request_id: str) -> Any:
    return next(
        item for item in manager._items.values() if item.request_id == request_id
    )


@pytest.mark.asyncio
async def test_capacity_aware_partition_splits_cpu_and_gpu() -> None:
    """With the lever ON (default), a GPU item and a CPU item sharing
    principal/token/credential/optimizer/hardware land in DIFFERENT partitions,
    and the CPU item dispatches while the GPU item is unrunnable."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        default_optimizer_type="halo",
        capacity_aware_selection=True,
    )
    await manager.enqueue(
        _build_job(
            "req-gpu",
            "graph-gpu",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            api_credential_digest="cred-shared",
            optimizer_type="halo",
            hardware_requirements=HardwareRequirements(gpu=1),
            requires_gpu={"graph-gpu": True},
        )
    )
    await manager.enqueue(
        _build_job(
            "req-cpu",
            "graph-cpu",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            api_credential_digest="cred-shared",
            optimizer_type="halo",
            hardware_requirements=HardwareRequirements(gpu=1),
            requires_gpu={"graph-cpu": False},
        )
    )

    # The two items land in different partitions (the requires_gpu split).
    gpu_item = _item_by_request_id(manager, "req-gpu")
    cpu_item = _item_by_request_id(manager, "req-cpu")
    assert manager._partition_of(gpu_item) != manager._partition_of(cpu_item)

    # With only a CPU worker free, the GPU partition is unrunnable but the CPU
    # partition dispatches.
    reservation = await manager.reserve_batch(
        2, capacity=_free_capacity(cpu=("cpu-0",))
    )
    assert reservation is not None
    assert [item.request_id for item in reservation.selection.workflows] == ["req-cpu"]


@pytest.mark.asyncio
async def test_capacity_aware_off_restores_shared_partition() -> None:
    """With the lever OFF, the same two items land in the SAME partition, and
    the CPU item is blocked behind the unrunnable GPU item (head-of-line
    blocking)."""
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        cpu_worker_group_size=1,
        gpu_worker_group_size=1,
        default_optimizer_type="halo",
        capacity_aware_selection=False,
    )
    await manager.enqueue(
        _build_job(
            "req-gpu",
            "graph-gpu",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            api_credential_digest="cred-shared",
            optimizer_type="halo",
            hardware_requirements=HardwareRequirements(gpu=1),
            requires_gpu={"graph-gpu": True},
        )
    )
    await manager.enqueue(
        _build_job(
            "req-cpu",
            "graph-cpu",
            principal_id="p-shared",
            dispatch_token="tok-shared",
            api_credential_digest="cred-shared",
            optimizer_type="halo",
            hardware_requirements=HardwareRequirements(gpu=1),
            requires_gpu={"graph-cpu": False},
        )
    )

    # The two items land in the SAME partition (requires_gpu dropped from key).
    gpu_item = _item_by_request_id(manager, "req-gpu")
    cpu_item = _item_by_request_id(manager, "req-cpu")
    assert manager._partition_of(gpu_item) == manager._partition_of(cpu_item)

    # With the lever off the server passes no capacity, so selection is
    # capacity-blind: both items co-batch in the single shared partition. The
    # CPU item cannot run ahead of the GPU item.
    reservation = await manager.reserve_batch(2)
    assert reservation is not None
    assert {item.request_id for item in reservation.selection.workflows} == {
        "req-gpu",
        "req-cpu",
    }


@pytest.mark.asyncio
async def test_capacity_aware_lever_sets_requires_gpu() -> None:
    """With the lever on the key carries the GPU class; with it off it is None."""
    on_manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        default_optimizer_type="halo",
        capacity_aware_selection=True,
    )
    off_manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=_priority_quantums(8),
        default_optimizer_type="halo",
        capacity_aware_selection=False,
    )
    job = _build_job(
        "req-gpu",
        "graph-gpu",
        principal_id="p-shared",
        dispatch_token="tok-shared",
        api_credential_digest="cred-shared",
        optimizer_type="halo",
        requires_gpu={"graph-gpu": True},
    )
    await on_manager.enqueue(job)
    await off_manager.enqueue(job)

    on_item = _item_by_request_id(on_manager, "req-gpu")
    off_item = _item_by_request_id(off_manager, "req-gpu")
    on_key = on_manager._partition_of(on_item)
    off_key = off_manager._partition_of(off_item)

    assert on_key.requires_gpu is not None
    assert off_key.requires_gpu is None
    assert on_key._replace(requires_gpu=None) == off_key


# Fixed scenario: one partition, six candidates across three users with
# distinct models, system prompts, node counts and enqueue times, batch size
# 3. The second variant starves w3. Each case pins the exact batch
# reserve_batch returns.

_SCENARIO_SPECS = [
    # (request_id, user_id, model, prompt, n_nodes, enqueued_at)
    ("req-a", "u1", "llama-7b", "alpha", 1, 3.0),
    ("req-b", "u1", "llama-7b", "alpha", 1, 4.0),
    ("req-c", "u2", "llama-13b", "beta", 2, 1.0),
    ("req-d", "u2", "llama-13b", "beta", 2, 2.0),
    ("req-e", "u3", "gpt-3.5", "gamma", 3, 5.0),
    ("req-f", "u3", "gpt-3.5", "gamma", 3, 6.0),
]
_SCENARIO_IDS = ["w1", "w2", "w3", "w4", "w5", "w6"]

# Expected ordered workflow_id lists from reserve_batch.
_SCENARIO_EXPECTED: dict[tuple[str, bool], list[str]] = {
    ("default", False): ["w1", "w3", "w5"],
    ("fifo", False): ["w3", "w4", "w1"],
    ("plas", False): ["w3", "w4", "w1"],
    ("lpt", False): ["w5", "w6", "w3"],
    ("spt", False): ["w1", "w2", "w3"],
    ("cohort_pack", False): ["w3"],
    ("default", True): ["w3", "w4", "w5"],
    ("fifo", True): ["w3", "w4", "w5"],
    ("plas", True): ["w3", "w4", "w5"],
    ("lpt", True): ["w3", "w4", "w5"],
    ("spt", True): ["w3", "w4", "w5"],
    ("cohort_pack", True): ["w3", "w4", "w5"],
}


def _build_scenario_graph(model: str, prompt: str, n_nodes: int) -> RuntimeGraph:
    nodes: dict[str, RuntimeOp] = {}
    node_order: list[str] = []
    prev: str | None = None
    for idx in range(n_nodes):
        node_id = f"n{idx}"
        deps = (prev,) if prev else ()
        nodes[node_id] = runtime_op(
            node_id=node_id,
            task_type="inference",
            backend="vllm",
            model=model,
            data_spec={
                "type": "graph_template",
                "template": {
                    "name": "format",
                    "columns": [],
                    "options": {
                        "format": {
                            "messages": [
                                {"role": "system", "content": prompt},
                                {"role": "user", "content": "hi"},
                            ]
                        }
                    },
                },
            },
            model_spec={},
            inference_spec={},
            dependencies=deps,
        )
        node_order.append(node_id)
        prev = node_id
    return RuntimeGraph(
        nodes=nodes,
        node_order=node_order,
        output_node_map={node_order[-1]: "output"},
    )


async def _reserve_scenario_batch(policy: str, starved: bool) -> list[str]:
    quantums = {priority: 0 for priority in Priority}
    quantums[Priority.HIGH] = 10
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=quantums,
        starvation_limit=2,
        policy=policy,
    )
    items: list[Any] = []
    with patch(
        "lumilake_server.runtime.job_manager.priority_queue.unique_id",
        side_effect=iter(_SCENARIO_IDS),
    ):
        for (req, user, model, prompt, n_nodes, enq), wid in zip(
            _SCENARIO_SPECS, _SCENARIO_IDS
        ):
            graph = _build_scenario_graph(model, prompt, n_nodes)
            job = Job(
                request_id=req,
                runtime_graphs={req: graph},
                data_profile_graphs={req: graph},
                dsl_graphs={req: cast(Any, object())},
                workflow_slices={req: _slice_meta(req)},
                config=LumilakeRequestConfig(
                    priority=Priority.HIGH,
                    user_id=user,
                    principal_id="p",
                ),
            )
            (item,) = await manager.enqueue(job)
            item.enqueued_at = enq
            items.append(item)
    if starved:
        items[2].miss_count = 2  # w3 (req-c)
    reservation = await manager.reserve_batch(3)
    assert reservation is not None
    return [item.workflow_id for item in reservation.selection.workflows]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy", ["default", "fifo", "plas", "lpt", "spt", "cohort_pack"]
)
@pytest.mark.parametrize("starved", [False, True])
async def test_reserve_batch_selection_per_policy(policy: str, starved: bool) -> None:
    got = await _reserve_scenario_batch(policy, starved)
    assert got == _SCENARIO_EXPECTED[(policy, starved)]


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["default", "fifo"])
async def test_affinity_selection_debug_log(
    policy: str, caplog: pytest.LogCaptureFixture
) -> None:
    quantums = {priority: 0 for priority in Priority}
    quantums[Priority.HIGH] = 2
    manager = PriorityJobManager(
        optimizer=MagicMock(spec=BaseOptimizer),
        quantums=quantums,
        starvation_limit=2,
        policy=policy,
        logger=logging.getLogger("test-policy-log"),
    )
    for req, graph in (("req-a", "a-1"), ("req-b", "b-1")):
        await manager.enqueue(
            _build_job(req, graph, user_id=req, priority=Priority.HIGH)
        )

    with caplog.at_level(logging.DEBUG, logger="test-policy-log"):
        reservation = await manager.reserve_batch(2)
    assert reservation is not None

    records = [
        r
        for r in caplog.records
        if r.name == "test-policy-log.JobManager"
        and r.getMessage().startswith("Affinity selected ids=")
    ]
    if policy == "default":
        assert len(records) == 1
        message = records[0].getMessage()
        assert "req-a" in message and "req-b" in message
    else:
        assert records == []
