"""Client environment variables tests clear before resolving configuration."""

import pytest


def clear_client_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the client settings a developer shell may export."""
    monkeypatch.delenv("LUMILAKE_API_KEY", raising=False)
    monkeypatch.delenv("LUMILAKE_BASE_URL", raising=False)


@pytest.fixture(autouse=True)
def clear_client_env_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test without a client setting exported from the shell."""
    clear_client_env(monkeypatch)
