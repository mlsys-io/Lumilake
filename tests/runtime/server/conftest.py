from collections.abc import Generator

import pytest

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.runtime.optimizer.process import stop_optimizer_process
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.support.runtime_server import cleanup_runtime_result_dirs, make_server


@pytest.fixture
def server_factory():
    return make_server


@pytest.fixture(autouse=True)
def _reset_job_storage() -> Generator[None, None, None]:
    job_storage_module._job_storage = InMemoryJobStorage()
    try:
        yield
    finally:
        cleanup_runtime_result_dirs()


@pytest.fixture(autouse=True)
def _stop_warm_optimizer_process() -> Generator[None, None, None]:
    stop_optimizer_process()
    yield
    stop_optimizer_process()
