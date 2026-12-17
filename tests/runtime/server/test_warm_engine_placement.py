from types import SimpleNamespace

import pytest
from flowmesh.models.tasks import TaskStatusRow

from lumilake_hook import GpuDevice
from lumilake_server.runtime.capacity import FreeCapacity
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.worker_capability import engine_identity
from tests.support.runtime_server import make_runtime_op
from tests.support.worker_profiles import worker_profile

_SRC = {"type": "huggingface", "identifier": "m", "revision": "main"}
_VLLM = {"source": _SRC, "vllm": {"gpu_memory_utilization": 0.8}}
_OP = make_runtime_op("n").model_copy(update={"backend": "vllm", "model_spec": _VLLM})
_BOTH = FreeCapacity(
    cpu_worker_ids=(),
    gpu_worker_ids=("gpu-a", "gpu-b"),
    profiles={n: worker_profile(devices=(GpuDevice(),)) for n in ("gpu-a", "gpu-b")},
)


def _row(w, status="DONE", started=900.0, finished=910.0, attempts=1):
    return TaskStatusRow(
        task_id="t",
        status=status,
        assigned_worker=w,
        started_ts=started,
        finished_ts=finished,
        attempts=attempts,
    )


def _batch(op):
    graph = RuntimeGraph(nodes={"n": op}, node_order=["n"])
    return SimpleNamespace(
        config=SimpleNamespace(hardware_requirements=None),
        workflows=[SimpleNamespace(request_id="r", id="w")],
        runtime_graphs={"g": graph},
    )


def test_engine_identity_is_conservative() -> None:
    base = engine_identity(_OP)
    assert base is not None
    dev = _OP.model_copy(
        update={"model_spec": {**_VLLM, "source": {**_SRC, "revision": "dev"}}}
    )
    assert engine_identity(dev) != base
    for u in (
        {"backend": "transformers"},
        {
            "model_spec": {
                "source": _SRC,
                "vllm": {"gpu_memory_utilization": 0.8, "lora": "x"},
            }
        },
        {"inference_spec": {"num_beams": 2}},
    ):
        assert engine_identity(_OP.model_copy(update=u)) is None


@pytest.mark.asyncio
async def test_warm_worker_preferred_and_invalidated(server_factory) -> None:
    server = server_factory()
    server.config.gpu_worker_group_size = 1
    server.config.cpu_worker_group_size = 0
    clock = {"t": 920.0}
    server.runtime_manager._now = lambda: clock["t"]
    rm, engine = server.runtime_manager, engine_identity(_OP)

    async def claim(free=_BOTH, batch=None):
        got = await server._try_claim_workers(batch or _batch(_OP), free)
        if got:
            await server._release_workers(got)
        return got

    rm._record_engine_evidence(_row("gpu-b"), engine)
    assert await claim() == ["gpu-b"]
    clock["t"] = 955.0
    assert await claim() == ["gpu-b"]
    clock["t"] = 955.1
    assert await claim() == ["gpu-a"]
    clock["t"] = 920.0
    for bad in (
        _row("gpu-b", attempts=2),
        _row("gpu-b", started=None),
        _row("gpu-b"),
        _row("gpu-b", status="FAILED"),
    ):
        rm._record_engine_evidence(bad, engine)
    rm._record_engine_evidence(_row("gpu-b", attempts=2), engine)
    assert await claim() == ["gpu-a"]
    rm._record_engine_evidence(_row("gpu-b"), engine)
    assert await claim(
        FreeCapacity(
            cpu_worker_ids=(),
            gpu_worker_ids=("gpu-b",),
            profiles={"gpu-b": _BOTH.profiles["gpu-b"]},
        )
    ) == ["gpu-b"]
    dev = _OP.model_copy(
        update={"model_spec": {**_VLLM, "source": {**_SRC, "identifier": "m2"}}}
    )
    assert await claim(batch=_batch(dev)) == ["gpu-a"]
    rm.note_worker_instances({"gpu-b": ("new", 1)})
    assert await claim() == ["gpu-a"]
    server.config.gpu_worker_group_size = 2
    assert await claim() == ["gpu-a", "gpu-b"]
