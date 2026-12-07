"""Fixtures shared by the CLI tests."""

import pytest
from typer.testing import CliRunner


@pytest.fixture
def runner() -> CliRunner:
    """A Typer runner for one CLI invocation."""
    return CliRunner()
