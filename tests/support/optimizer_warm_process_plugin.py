"""Plugin advertising optimizers that probe the warm optimizer process."""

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

SLOW_OPTIMIZER_TYPE = "warm-slow"
DELAY_OPTIMIZER_TYPE = "warm-delay"
PID_OPTIMIZER_TYPE = "warm-pid"
TOKEN_OPTIMIZER_TYPE = "warm-token"
DEAD_OPTIMIZER_TYPE = "warm-dead"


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


class _DelayOptimizer(BaseOptimizer):
    def generate_schedule(
        self,
        graph: Any,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        time.sleep(0.6)
        worker = worker_names[0] if worker_names else "worker-1"
        return Schedule(worker_assignment={worker: [f"pid-{os.getpid()}"]})


class _PidOptimizer(BaseOptimizer):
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
        return Schedule(worker_assignment={worker: [f"pid-{os.getpid()}"]})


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


class _WarmProvider:
    def list_optimizers(self) -> list[str]:
        return [
            SLOW_OPTIMIZER_TYPE,
            DELAY_OPTIMIZER_TYPE,
            PID_OPTIMIZER_TYPE,
            TOKEN_OPTIMIZER_TYPE,
            DEAD_OPTIMIZER_TYPE,
        ]

    def create_optimizer(self, optimizer_type: str, **kwargs: Any) -> OptimizerHandle:
        classes: dict[str, type[BaseOptimizer]] = {
            SLOW_OPTIMIZER_TYPE: _SlowOptimizer,
            DELAY_OPTIMIZER_TYPE: _DelayOptimizer,
            PID_OPTIMIZER_TYPE: _PidOptimizer,
            TOKEN_OPTIMIZER_TYPE: _TokenOptimizer,
            DEAD_OPTIMIZER_TYPE: _DeadOptimizer,
        }
        optimizer_class = classes[optimizer_type]
        return optimizer_class(**kwargs)


def install() -> BaseBindings:
    return BaseBindings(optimizer_providers=(_WarmProvider(),))
