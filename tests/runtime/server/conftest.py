from collections.abc import Generator
from typing import Any

import pytest

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_hook import WorkerProfile
from lumilake_server.hooks.security import runtime_token_var
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.optimizer.process import stop_optimizer_process
from lumilake_server.runtime.runtime_graph import RuntimeGraph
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


def graph() -> RuntimeGraph:
    return RuntimeGraph(nodes={}, node_order=[], output_node_map={}, dsl_to_runtime={})


async def schedule(
    server: Any,
    optimizer_type: str,
    *,
    request_id: str = "req-1",
    bearer_token: str | None = None,
) -> Schedule:
    token = runtime_token_var.set(bearer_token)
    try:
        result: Schedule = await server._generate_schedule(
            request_id=request_id,
            batch_id="batch-1",
            optimizer_type=optimizer_type,
            runtime_graph=graph(),
            selected_workers=["w1"],
            worker_profiles={"w1": WorkerProfile()},
            data_profile_results={},
        )
    finally:
        runtime_token_var.reset(token)
    return result
