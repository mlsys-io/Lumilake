"""Verify /jobs/preview surfaces job-manager + optimizer timings."""

import pytest

from lumilake_hook import GpuDevice, WorkerGpu, WorkerProfile
from tests.support.runtime_graphs import tiny_preview_graphs


@pytest.mark.asyncio
async def test_preview_schedule_surfaces_control_plane_timings(
    server_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = server_factory()
    graphs = tiny_preview_graphs()

    async def _stub_select_workers(
        _runtime_graph, _hardware=None
    ) -> tuple[list[str], dict[str, WorkerProfile]]:
        return ["gpu-worker"], {
            "gpu-worker": WorkerProfile(gpu=WorkerGpu(devices=(GpuDevice(),)))
        }

    monkeypatch.setattr(
        server, "_select_preview_workers_and_profiles", _stub_select_workers
    )

    preview = await server.preview_schedule(graphs=graphs, data_profile_results={})

    assert preview.selection_seconds is not None
    assert preview.clustering_seconds is not None
    assert preview.optimization_seconds is not None
    assert isinstance(preview.selection_seconds, float)
    assert isinstance(preview.clustering_seconds, float)
    assert isinstance(preview.optimization_seconds, float)
    assert preview.selection_seconds >= 0.0
    assert preview.clustering_seconds >= 0.0
    assert preview.optimization_seconds > 0.0
    assert preview.selected_workers == ["gpu-worker"]
    assert preview.merged_runtime_node_count > 0
