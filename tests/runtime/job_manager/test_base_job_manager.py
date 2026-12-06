"""The base job manager is an abstract contract: every method must raise
``NotImplementedError`` rather than silently returning ``None``. A silent
``None`` return would let a partially-implemented manager appear to work
while dropping work — the same inert-feature pattern this branch keeps
catching."""

from collections.abc import Iterable
from typing import Any

import pytest

from lumilake_server.runtime.capacity import FreeCapacity
from lumilake_server.runtime.job_manager.base import (
    BaseJobManager,
    BatchReservation,
    BatchSelection,
    Job,
    WorkflowItem,
)
from lumilake_server.runtime.protocol import LumilakeRequestConfig

_CONFIG = LumilakeRequestConfig(user_id="u", principal_id="p")


class _StubManager(BaseJobManager):
    """A concrete manager whose every body is the base's own."""

    async def enqueue(self, job: Job) -> list[WorkflowItem]:
        raise NotImplementedError

    async def has_work(self) -> bool:
        raise NotImplementedError

    async def wait_for_work(self) -> None:
        raise NotImplementedError

    async def get_pending_stats(self) -> tuple[int, float | None]:
        raise NotImplementedError

    async def reserve_batch(
        self, batch_size: int, *, capacity: FreeCapacity | None = None
    ) -> BatchReservation | None:
        raise NotImplementedError

    async def commit_reservation(self, reservation: BatchReservation) -> None:
        raise NotImplementedError

    async def abort_reservation(
        self, reservation: BatchReservation, *, reason: Any = None
    ) -> None:
        raise NotImplementedError

    def finalize_workflows(self, workflow_ids: Iterable[str]) -> None:
        raise NotImplementedError

    async def remove_workflows(self, workflow_ids: Iterable[str]) -> None:
        raise NotImplementedError

    def get_workflow(self, workflow_id: str) -> WorkflowItem:
        raise NotImplementedError


def _bare() -> BaseJobManager:
    """The stub the base bodies are invoked on; they never touch ``self``."""
    return _StubManager()


def _job() -> Job:
    return Job(
        request_id="req-1",
        runtime_graphs={},
        data_profile_graphs={},
        dsl_graphs={},
        workflow_slices={},
        config=_CONFIG,
    )


def _reservation() -> BatchReservation:
    return BatchReservation(
        selection=BatchSelection(
            workflows=[], runtime_graphs={}, data_profile_graphs={}, config=_CONFIG
        )
    )


@pytest.mark.asyncio
async def test_base_enqueue_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        await BaseJobManager.enqueue(_bare(), _job())


@pytest.mark.asyncio
async def test_base_has_work_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        await BaseJobManager.has_work(_bare())


@pytest.mark.asyncio
async def test_base_wait_for_work_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        await BaseJobManager.wait_for_work(_bare())


@pytest.mark.asyncio
async def test_base_get_pending_stats_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        await BaseJobManager.get_pending_stats(_bare())


@pytest.mark.asyncio
async def test_base_reserve_batch_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        await BaseJobManager.reserve_batch(_bare(), 1)


@pytest.mark.asyncio
async def test_base_commit_reservation_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        await BaseJobManager.commit_reservation(_bare(), _reservation())


@pytest.mark.asyncio
async def test_base_abort_reservation_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        await BaseJobManager.abort_reservation(_bare(), _reservation())


def test_base_finalize_workflows_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        BaseJobManager.finalize_workflows(_bare(), [])


def test_base_get_workflow_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        BaseJobManager.get_workflow(_bare(), "wf")
