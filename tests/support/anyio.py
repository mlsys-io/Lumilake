"""Fixtures shared by the async server route tests."""

import pytest


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
