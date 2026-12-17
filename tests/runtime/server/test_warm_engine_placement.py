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


def _free(*ids: str) -> FreeCapacity:
    return FreeCapacity((), ids, {i: _P[i] for i in ids})


def _row(**k: Any) -> TaskStatusRow:
    base = TaskStatusRow(task_id="t", assigned_worker="gpu-b", status="DONE")
    return base.model_copy(
        update={"started_ts": 900.0, "finished_ts": 910.0, "attempts": 1, **k}
    )


def _batch(op: Any) -> Any:
    g = RuntimeGraph(nodes={"n": op}, node_order=["n"])
    return SimpleNamespace(
        config=SimpleNamespace(hardware_requirements=None),
        workflows=[SimpleNamespace(request_id="r", id="w")],
        runtime_graphs={"g": g},
    )


def _with(model_spec: dict[str, Any]) -> Any:
    return _OP.model_copy(update={"model_spec": model_spec})


def test_engine_identity_refuses_unsupported_engines() -> None:
    lora = {"model_spec": {"source": _SRC, "vllm": {"lora": "x"}}}
    for update in (
        {"backend": "transformers"},
        lora,
        {"inference_spec": {"num_beams": 2}},
    ):
        assert engine_identity(_OP.model_copy(update=update)) is None
    dev = _with({**_VLLM, "source": {**_SRC, "revision": "dev"}})
    assert engine_identity(dev) not in (None, engine_identity(_OP))


@pytest.mark.asyncio
async def test_warm_worker_preferred_and_invalidated(server_factory: Any) -> None:
    s = server_factory()
    s.config.gpu_worker_group_size, s.config.cpu_worker_group_size = 1, 0
    clock, rm = {"t": 920.0}, s.runtime_manager
    rm._now, eng = lambda: clock["t"], engine_identity(_OP)

    async def claim(free: Any = _free("gpu-a", "gpu-b"), op: Any = _OP) -> list[str]:
        got = await s._try_claim_workers(_batch(op), free)
        await s._release_workers(got)
        return got

    rm._record_engine_evidence(_row(), eng)
    assert await claim() == ["gpu-b"]
    for now, want in ((955.0, "gpu-b"), (955.1, "gpu-a")):
        clock["t"] = now
        assert await claim() == [want]
    clock["t"] = 920.0
    other = _with({**_VLLM, "source": {**_SRC, "identifier": "m2"}})
    for bad, ident in (
        (_row(attempts=2), eng),
        (_row(started_ts=None), eng),
        (_row(status="FAILED"), eng),
        (_row(status="RUNNING"), engine_identity(other)),
    ):
        rm._record_engine_evidence(_row(), eng)
        rm._record_engine_evidence(bad, ident)
        assert await claim() == ["gpu-a"]
    rm._record_engine_evidence(_row(), eng)
    rm._record_engine_evidence(_row(status="RUNNING"), eng)
    assert await claim() == ["gpu-b"]
    assert await claim(_free("gpu-b")) == ["gpu-b"]
    assert await claim(op=other) == ["gpu-a"]
    rm.note_worker_instances({"gpu-b": ("new", 1)})
    assert await claim() == ["gpu-a"]
    s.config.gpu_worker_group_size = 2
    assert await claim() == ["gpu-a", "gpu-b"]
