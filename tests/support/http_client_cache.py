"""Drop the per-loop httpx client cache between tests."""

from collections.abc import Iterator

import pytest

from lumilake_server.runtime import flowmesh_client


@pytest.fixture(autouse=True)
def drop_http_client_cache() -> Iterator[None]:
    """Clear the client cache after each test; the loop dies with the test."""
    yield
    with flowmesh_client._http_clients_lock:
        flowmesh_client._http_clients.clear()
