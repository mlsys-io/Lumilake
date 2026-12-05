"""Optimizer provider fixtures shared by the optimizer route tests."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pytest

from lumilake_hook import DataProfileResultRow, WorkerProfile
from lumilake_server.runtime.optimizer import OPTIMIZER_PROVIDERS
from lumilake_server.runtime.optimizer.base import BaseOptimizer, Schedule
from lumilake_server.runtime.runtime_graph import RuntimeGraph


class StubOptimizer(BaseOptimizer):
    def generate_schedule(
        self,
        graph: RuntimeGraph,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        return Schedule(worker_assignment={})


class StubProvider:
    """A provider advertising ``types`` and recording every create call."""

    def __init__(self, types: list[str]) -> None:
        self._types = types
        self.create_calls: list[tuple[str, dict[str, Any]]] = []

    def list_optimizers(self) -> list[str]:
        return list(self._types)

    def create_optimizer(self, optimizer_type: str, **kwargs: Any) -> BaseOptimizer:
        self.create_calls.append((optimizer_type, kwargs))
        return StubOptimizer()


@pytest.fixture
def clean_providers() -> Iterator[None]:
    """Snapshot and restore OPTIMIZER_PROVIDERS around each test."""
    snapshot = list(OPTIMIZER_PROVIDERS)
    OPTIMIZER_PROVIDERS.clear()
    yield
    OPTIMIZER_PROVIDERS.clear()
    OPTIMIZER_PROVIDERS.extend(snapshot)
