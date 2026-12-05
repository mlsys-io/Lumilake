"""The generated task runtime, materialized once for the step-execution tests."""

from pathlib import Path

import pytest

from lumilake_server.runtime import python_step


@pytest.fixture(scope="session")
def task_runtime_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the generated task runtime once into a pytest-managed directory."""
    path = tmp_path_factory.mktemp("task-runtime") / "lumilake-runtime.py"
    path.write_bytes(python_step.runtime_blob().body)
    return path
