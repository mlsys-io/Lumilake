import pytest

from lumilake_hook import GpuDevice
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.runtime_server import make_runtime_op
from tests.support.worker_profiles import worker_profile

_SMALL = worker_profile(devices=(GpuDevice(),), gpu_memory_fraction=0.1)
_BIG = worker_profile(devices=(GpuDevice(),), gpu_memory_fraction=0.8)
_OP = make_runtime_op("n").model_copy(
    update={
        "backend": "vllm",
        "model": "Qwen/Qwen3-8B",
        "model_spec": {"vllm": {"gpu_memory_utilization": 0.8}},
    }
)
_GRAPH = RuntimeGraph(nodes={"n": _OP}, node_order=["n"], output_node_map={})


def test_a_node_lands_only_on_a_worker_whose_fraction_holds_it() -> None:
    optimizer = HaloOptimizer()
    shared = {"gpu-small": _SMALL, "gpu-big": _BIG}
    whole = {"gpu-whole": worker_profile(devices=(GpuDevice(),))}
    for profiles, expected in ((shared, "gpu-big"), (whole, "gpu-whole")):
        schedule = optimizer.generate_schedule(_GRAPH, list(profiles), profiles)
        placed = [w for w, ids in schedule.worker_assignment.items() if ids]
        assert placed == [expected]
    with pytest.raises(RuntimeError) as raised:
        optimizer.generate_schedule(_GRAPH, ["gpu-small"], {"gpu-small": _SMALL})
    cause = str(raised.value.__cause__)
    assert "gpu_memory_utilization=0.8" in cause
    assert "Claimed GPU worker fractions" in cause
