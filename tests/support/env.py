"""The client environment a configuration test starts from."""

import pytest


@pytest.fixture
def cleared_client_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the test without a client setting exported from the shell."""
    monkeypatch.delenv("LUMILAKE_API_KEY", raising=False)
    monkeypatch.delenv("LUMILAKE_BASE_URL", raising=False)
