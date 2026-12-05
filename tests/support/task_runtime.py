"""The generated task runtime, materialized once for the step-execution tests."""

from pathlib import Path

import pytest

from lumilake_server.runtime import python_step

_RUNTIME_MOUNT: dict[str, str] = {}


@pytest.fixture(scope="session", autouse=True)
def task_runtime_mount(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Write the generated task runtime once into a pytest-managed directory."""
    path = tmp_path_factory.mktemp("task-runtime") / "lumilake-runtime.py"
    path.write_bytes(python_step.runtime_blob().body)
    _RUNTIME_MOUNT["path"] = str(path)


def runtime_mount_path() -> Path:
    """The on-disk copy of the generated task runtime."""
    return Path(_RUNTIME_MOUNT["path"])
