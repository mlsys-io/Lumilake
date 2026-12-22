"""Plugin advertising optimizers that probe the warm optimizer process.

One optimizer whose schedule pickles to a bulk payload, plus the small probe
optimizers the warm-process tests use. Spawned optimizer subprocesses import
plugins by module name, so this module lives on disk instead of being injected
through ``sys.modules``.
"""

import os
import time
from collections.abc import Mapping, Sequence
from typing import Any

from lumilake_hook import (
    BaseBindings,
    DataProfileResultRow,
    OptimizerHandle,
    Schedule,
    WorkerProfile,
    runtime_token_var,
)
from lumilake_server.runtime.optimizer.base import BaseOptimizer

OPTIMIZER_TYPE = "bulk-schedule"
PAYLOAD_BYTES = 1_000_000
SLOW_OPTIMIZER_TYPE = "warm-slow"
DELAY_OPTIMIZER_TYPE = "warm-delay"
PID_OPTIMIZER_TYPE = "warm-pid"
TOKEN_OPTIMIZER_TYPE = "warm-token"
DEAD_OPTIMIZER_TYPE = "warm-dead"
HANDLE_OPTIMIZER_TYPE = "warm-handle"


class _PidHandle:
    """A duck-typed OptimizerHandle, not a BaseOptimizer subclass."""

    def generate_schedule(
        self,
        graph: Any,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        worker = worker_names[0] if worker_names else "worker-1"
        return Schedule(worker_assignment={worker: [f"handle-pid-{os.getpid()}"]})


class _PidOptimizer(BaseOptimizer):
    def __init__(self, delay_s: float = 0.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._delay_s = delay_s

    def generate_schedule(
        self,
        graph: Any,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        if self._delay_s:
            time.sleep(self._delay_s)
        worker = worker_names[0] if worker_names else "worker-1"
        return Schedule(worker_assignment={worker: [f"pid-{os.getpid()}"]})


class _BulkScheduleOptimizer(BaseOptimizer):
    def generate_schedule(
        self,
        graph: Any,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        worker = worker_names[0] if worker_names else "worker-1"
        return Schedule(worker_assignment={worker: ["n" + "x" * PAYLOAD_BYTES]})


class _SlowOptimizer(BaseOptimizer):
    def generate_schedule(
        self,
        graph: Any,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        time.sleep(30)
        return Schedule(worker_assignment={})


class _TokenOptimizer(BaseOptimizer):
    def generate_schedule(
        self,
        graph: Any,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        worker = worker_names[0] if worker_names else "worker-1"
        return Schedule(
            worker_assignment={worker: [f"token-{runtime_token_var.get()}"]}
        )


class _DeadOptimizer(BaseOptimizer):
    def generate_schedule(
        self,
        graph: Any,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        os._exit(1)


_WARM_OPTIMIZERS: dict[str, tuple[type[BaseOptimizer], dict[str, Any]]] = {
    OPTIMIZER_TYPE: (_BulkScheduleOptimizer, {}),
    SLOW_OPTIMIZER_TYPE: (_SlowOptimizer, {}),
    DELAY_OPTIMIZER_TYPE: (_PidOptimizer, {"delay_s": 0.6}),
    PID_OPTIMIZER_TYPE: (_PidOptimizer, {}),
    TOKEN_OPTIMIZER_TYPE: (_TokenOptimizer, {}),
    DEAD_OPTIMIZER_TYPE: (_DeadOptimizer, {}),
}


class _WarmProvider:
    def list_optimizers(self) -> list[str]:
        return [*_WARM_OPTIMIZERS, HANDLE_OPTIMIZER_TYPE]

    def create_optimizer(self, optimizer_type: str, **kwargs: Any) -> OptimizerHandle:
        if optimizer_type == HANDLE_OPTIMIZER_TYPE:
            return _PidHandle()
        optimizer_class, defaults = _WARM_OPTIMIZERS[optimizer_type]
        return optimizer_class(**{**defaults, **kwargs})


def install() -> BaseBindings:
    return BaseBindings(optimizer_providers=(_WarmProvider(),))
