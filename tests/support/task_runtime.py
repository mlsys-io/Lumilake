"""The generated task runtime, materialized once for the step-execution tests."""

from pathlib import Path
from typing import Any

import pytest

from lumilake_server.runtime import python_step


def exec_main(source: str, runtime_path: Path) -> Any:
    """Execute generated step source against the runtime blob and return ``main``."""
    namespace: dict[str, Any] = {}
    mounted = source.replace(python_step.TASK_RUNTIME_MOUNT, str(runtime_path))
    exec(mounted, namespace)
    return namespace["main"]


@pytest.fixture(scope="session")
def task_runtime_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the generated task runtime once into a pytest-managed directory."""
    path = tmp_path_factory.mktemp("task-runtime") / "lumilake-runtime.py"
    path.write_bytes(python_step.runtime_blob().body)
    return path
