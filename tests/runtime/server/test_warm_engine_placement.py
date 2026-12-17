from types import SimpleNamespace
from typing import Any

import pytest
from flowmesh.models.tasks import TaskStatusRow

from lumilake_hook import GpuDevice
from lumilake_server.runtime.capacity import FreeCapacity
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.worker_capability import engine_identity
from tests.support.runtime_server import make_runtime_op
from tests.support.worker_profiles import worker_profile

_SRC: dict[str, Any] = {"type": "huggingface", "identifier": "m", "revision": "main"}
_VLLM: dict[str, Any] = {"source": _SRC, "vllm": {"gpu_memory_utilization": 0.8}}
_OP = make_runtime_op("n").model_copy(update={"backend": "vllm", "model_spec": _VLLM})
_P = {n: worker_profile(devices=(GpuDevice(),)) for n in ("gpu-a", "gpu-b")}


def _row(**k: Any) -> TaskStatusRow:
    return TaskStatusRow(
        task_id="t",
        assigned_worker="gpu-b",
        status="DONE",
        started_ts=900.0,
        finished_ts=910.0,
        attempts=1,
    ).model_copy(update=k)


def _batch(op: Any) -> Any:
    g = RuntimeGraph(nodes={"n": op}, node_order=["n"])
    return SimpleNamespace(
        config=SimpleNamespace(hardware_requirements=None),
        workflows=[SimpleNamespace(request_id="r", id="w")],
        runtime_graphs={"g": g},
    )


def test_engine_identity_is_conservative() -> None:
    base = engine_identity(_OP)
    assert base is not None
    src = {**_SRC, "revision": "dev"}
    assert (
        engine_identity(_OP.model_copy(update={"model_spec": {**_VLLM, "source": src}}))
        != base
    )
    lora = {"model_spec": {"source": _SRC, "vllm": {"lora": "x"}}}
    for u in ({"backend": "transformers"}, lora, {"inference_spec": {"num_beams": 2}}):
        assert engine_identity(_OP.model_copy(update=u)) is None


@pytest.mark.asyncio
async def test_warm_worker_preferred_and_invalidated(server_factory: Any) -> None:
    s = server_factory()
    s.config.gpu_worker_group_size, s.config.cpu_worker_group_size = 1, 0
    clock, rm = {"t": 920.0}, s.runtime_manager
    rm._now, eng = lambda: clock["t"], engine_identity(_OP)
    both = FreeCapacity((), ("gpu-a", "gpu-b"), _P)

    async def claim(free: Any = both, batch: Any = None) -> list[str]:
        got = await s._try_claim_workers(batch or _batch(_OP), free)
        if got:
            await s._release_workers(got)
        return got

    rm._record_engine_evidence(_row(), eng)
    assert await claim() == ["gpu-b"]
    clock["t"] = 955.0
    assert await claim() == ["gpu-b"]
    clock["t"] = 955.1
    assert await claim() == ["gpu-a"]
    clock["t"] = 920.0
    for bad in (_row(attempts=2), _row(started_ts=None), _row(status="FAILED")):
        rm._record_engine_evidence(bad, eng)
        assert await claim() == ["gpu-a"]
    rm._record_engine_evidence(_row(), eng)
    one = FreeCapacity((), ("gpu-b",), {"gpu-b": _P["gpu-b"]})
    assert await claim(one) == ["gpu-b"]
    dev = {"model_spec": {**_VLLM, "source": {**_SRC, "identifier": "m2"}}}
    assert await claim(batch=_batch(_OP.model_copy(update=dev))) == ["gpu-a"]
    rm.note_worker_instances({"gpu-b": ("new", 1)})
    assert await claim() == ["gpu-a"]
    s.config.gpu_worker_group_size = 2
    assert await claim() == ["gpu-a", "gpu-b"]
