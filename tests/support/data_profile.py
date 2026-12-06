"""Stable data-profiling fixtures for tests that plan retrieval profiles."""

from collections.abc import Iterator
from types import ModuleType

import pytest

from lumilake_hook import DataProfileCostEstimate
from tests.support.lumid_envs import set_lumid_env


def _offload() -> ModuleType:
    """The offload module, imported lazily since it imports the runtime graph."""
    from lumilake_server.utils import data_profile_offload

    return data_profile_offload


def pin_plan_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer every profile plan with one fixed estimate and no cached registry."""
    offload = _offload()
    set_lumid_env(monkeypatch)
    monkeypatch.setattr(
        offload,
        "_estimate_plan_variants",
        lambda **_kwargs: [
            DataProfileCostEstimate(
                plan_id="default",
                description="planner default",
                raw_cost=1.0,
                estimated_rows=7,
                footprints={},
            )
        ],
    )
    offload.data_profile_registry.clear()


@pytest.fixture
def pinned_data_profile(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pin the profile plan for the test and drop its registry afterwards."""
    pin_plan_variants(monkeypatch)
    yield
    _offload().data_profile_registry.clear()
