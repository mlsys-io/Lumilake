"""Lumid data settings shared by the tests that publish runtime blobs."""

import pytest

from lumilake import envs

LUMID_URL = "http://lumid-data"
LUMID_TOKEN = "test-token"


@pytest.fixture
def lumid_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(envs, "LUMID_DATA_URL", LUMID_URL)
    monkeypatch.setattr(envs, "LUMID_DATA_TOKEN", LUMID_TOKEN)
