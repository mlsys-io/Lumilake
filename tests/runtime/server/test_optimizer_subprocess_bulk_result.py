"""The warm optimizer process must hand back schedules larger than a pipe buffer.

The parent reads the pipe while the child is still sending the schedule.
"""

from typing import Any, cast

import pytest

from lumilake import envs
from lumilake_server.runtime.optimizer import OPTIMIZER_PROVIDERS
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support import optimizer_bulk_schedule_plugin
from tests.support.data_specs import runtime_op
from tests.support.optimizer_bulk_schedule_plugin import OPTIMIZER_TYPE, PAYLOAD_BYTES
from tests.support.runtime_server import RecordingRuntimeManager

_BULK_PLUGIN = "tests.support.optimizer_bulk_schedule_plugin"


@pytest.mark.asyncio
async def test_warm_process_returns_bulk_schedule(
    server_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = server_factory()
    server.runtime_manager = cast(Any, RecordingRuntimeManager())
    monkeypatch.setenv("LUMILAKE_PLUGINS", _BULK_PLUGIN)
    monkeypatch.setattr(envs, "LUMILAKE_PLUGINS", [_BULK_PLUGIN])
    monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 10)
    providers_snapshot = list(OPTIMIZER_PROVIDERS)
    OPTIMIZER_PROVIDERS.extend(
        optimizer_bulk_schedule_plugin.install().optimizer_providers
    )

    op = runtime_op(
        node_id="n1",
        task_type="inference",
        backend="vllm",
        model="gpt2",
        data_spec={},
        model_spec={},
        inference_spec={},
        dependencies=(),
    )
    graph = RuntimeGraph(
        nodes={"n1": op},
        node_order=["n1"],
        output_node_map={"n1": "out"},
        dsl_to_runtime={},
    )

    try:
        schedule = await server._generate_schedule(
            request_id="req-bulk",
            batch_id="batch-bulk",
            optimizer_type=OPTIMIZER_TYPE,
            runtime_graph=graph,
            selected_workers=["worker-1"],
            worker_profiles={"worker-1": {}},
            data_profile_results={},
        )
    finally:
        OPTIMIZER_PROVIDERS[:] = providers_snapshot

    assert schedule.worker_assignment["worker-1"] == ["n" + "x" * PAYLOAD_BYTES]
