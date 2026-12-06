"""Shared fixtures and the test import roots."""

import os

import pytest

pytest_plugins = [
    "tests.support.anyio",
    "tests.support.env",
    "tests.support.hooks",
    "tests.support.lumid_envs",
    "tests.support.data_profile",
    "tests.support.optimizer_providers",
    "tests.support.task_runtime",
]


def pytest_configure(config: pytest.Config) -> None:
    """Turn off the identity-provider requirement before any server import."""
    os.environ["LUMILAKE_REQUIRE_IDENTITY_PROVIDER"] = ""


@pytest.fixture(autouse=True)
def _drop_per_test_http_client_cache():
    """Drop the per-loop httpx client cache between tests; the loop dies
    with the test so we cannot ``aclose()`` safely."""
    from lumilake_server.runtime import flowmesh_client

    yield
    with flowmesh_client._http_clients_lock:
        flowmesh_client._http_clients.clear()
