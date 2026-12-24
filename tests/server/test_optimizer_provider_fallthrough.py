"""Tests for create_optimizer fall-through to registered OptimizerProviders."""

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from lumilake_hook import DataProfileResultRow, WorkerProfile
from lumilake_server.runtime.optimizer import (
    OPTIMIZER_PROVIDERS,
    OPTIMIZER_TYPES,
    create_optimizer,
)
from lumilake_server.runtime.optimizer.base import BaseOptimizer, Schedule
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.optimizer_providers import StubOptimizer, StubProvider

pytestmark = pytest.mark.usefixtures("clean_providers")


def test_local_type_returns_local_optimizer() -> None:
    assert "halo" in OPTIMIZER_TYPES
    optimizer = create_optimizer("halo")
    assert isinstance(optimizer, OPTIMIZER_TYPES["halo"])


def test_provider_type_calls_provider_create() -> None:
    provider = StubProvider(["remote-alpha"])
    OPTIMIZER_PROVIDERS.append(provider)

    optimizer = create_optimizer("remote-alpha")

    assert isinstance(optimizer, StubOptimizer)
    assert provider.create_calls == [("remote-alpha", {})]


def test_provider_receives_kwargs() -> None:
    provider = StubProvider(["remote-beta"])
    OPTIMIZER_PROVIDERS.append(provider)

    create_optimizer("remote-beta", extra_param="val")

    assert provider.create_calls == [("remote-beta", {"extra_param": "val"})]


@pytest.mark.parametrize(
    "with_provider",
    [
        pytest.param(False, id="no_providers"),
        pytest.param(True, id="with_providers"),
    ],
)
def test_unknown_type_raises_value_error(with_provider: bool) -> None:
    if with_provider:
        OPTIMIZER_PROVIDERS.append(StubProvider(["provider-only"]))
    with pytest.raises(ValueError, match="totally-unknown"):
        create_optimizer("totally-unknown")


def test_first_matching_provider_wins() -> None:
    first = StubProvider(["shared-type"])
    second = StubProvider(["shared-type"])
    OPTIMIZER_PROVIDERS.extend([first, second])

    create_optimizer("shared-type")

    assert len(first.create_calls) == 1
    assert len(second.create_calls) == 0


def test_local_type_takes_priority_over_provider() -> None:
    provider = StubProvider(["halo"])
    OPTIMIZER_PROVIDERS.append(provider)

    optimizer = create_optimizer("halo")

    assert isinstance(optimizer, OPTIMIZER_TYPES["halo"])
    assert provider.create_calls == []


@pytest.mark.parametrize("variant", ["remotex", "RemoteX", "REMOTEX"])
def test_provider_mixed_case_name_resolved(variant: str) -> None:
    """create_optimizer resolves a provider's "RemoteX" regardless of input casing."""
    provider = StubProvider(["RemoteX"])
    OPTIMIZER_PROVIDERS.append(provider)

    optimizer = create_optimizer(variant)

    assert isinstance(optimizer, StubOptimizer)
    assert provider.create_calls == [("RemoteX", {})]


class _DuckHandle:
    """A provider handle that is not a BaseOptimizer subclass."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate_schedule(
        self,
        graph: RuntimeGraph,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        self.calls.append(worker_names[0] if worker_names else "")
        return Schedule(worker_assignment={"w1": ["n1"]})


class _DuckProvider:
    def __init__(self) -> None:
        self.handle = _DuckHandle()

    def list_optimizers(self) -> list[str]:
        return ["duck-handle"]

    def create_optimizer(self, optimizer_type: str, **kwargs: Any) -> Any:
        return self.handle


def test_duck_typed_provider_handle_is_wrapped_as_base_optimizer() -> None:
    provider = _DuckProvider()
    OPTIMIZER_PROVIDERS.append(provider)

    optimizer = create_optimizer("Duck-Handle")

    assert isinstance(optimizer, BaseOptimizer)
    schedule = optimizer.generate_schedule(
        RuntimeGraph(nodes={}, node_order=[], output_node_map={}, dsl_to_runtime={}),
        ["w1"],
        {"w1": WorkerProfile()},
        {},
    )
    assert schedule == Schedule(worker_assignment={"w1": ["n1"]})
    assert provider.handle.calls == ["w1"]
