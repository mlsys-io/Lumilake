"""Lumid data settings shared by the tests that publish runtime blobs."""

import pytest

from lumilake import envs

LUMID_URL = "http://lumid-data"
LUMID_TOKEN = "test-token"
RUNTIME_TOKEN = "test" + "-pat"


def set_lumid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the lumid-data client at the test's own fixture service."""
    monkeypatch.setattr(envs, "LUMID_DATA_URL", LUMID_URL)
    monkeypatch.setattr(envs, "LUMID_DATA_TOKEN", LUMID_TOKEN)


def set_runtime_token(
    monkeypatch: pytest.MonkeyPatch,
    token: str = RUNTIME_TOKEN,
    **module_env: str,
) -> None:
    """Give the server a runtime bearer, plus any module-level settings."""
    monkeypatch.setattr(envs, "RUNTIME_TOKEN", token)
    for name, value in module_env.items():
        monkeypatch.setattr(envs, name, value)


@pytest.fixture
def lumid_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    set_lumid_env(monkeypatch)


@pytest.fixture(autouse=True)
def runtime_and_lumid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test the runtime bearer and the lumid-data fixture service."""
    set_lumid_env(monkeypatch)
    set_runtime_token(monkeypatch)


@pytest.fixture(autouse=True)
def runtime_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test the runtime bearer."""
    set_runtime_token(monkeypatch)
