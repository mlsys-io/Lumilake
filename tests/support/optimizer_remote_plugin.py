"""Optimizer plugin for the remote in-process scheduling tests.

Advertises one optimizer that builds the server's ``RemoteOptimizer`` and one
plain plugin optimizer that reports the process id it ran in.
"""

import os
from collections.abc import Mapping, Sequence
from typing import Any

from lumilake_hook import (
    BaseBindings,
    DataProfileResultRow,
    OptimizerHandle,
    Schedule,
    WorkerProfile,
)
from lumilake_server.runtime.optimizer.base import BaseOptimizer
from lumilake_server.runtime.optimizer.remote import RemoteOptimizer

REMOTE_OPTIMIZER_TYPE = "fake-remote-async"
PLUGIN_OPTIMIZER_TYPE = "fake-plugin-isolated"


class _RemoteProvider:
    def list_optimizers(self) -> list[str]:
        return [REMOTE_OPTIMIZER_TYPE]

    def create_optimizer(self, optimizer_type: str, **kwargs: Any) -> OptimizerHandle:
        base_url = os.environ["FAKE_REMOTE_OPTIMIZER_URL"]
        return RemoteOptimizer(
            base_url=base_url, optimizer_type="halo-greedy", **kwargs
        )


class _ProcessIdOptimizer(BaseOptimizer):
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


class _PluginProvider:
    def list_optimizers(self) -> list[str]:
        return [PLUGIN_OPTIMIZER_TYPE]

    def create_optimizer(self, optimizer_type: str, **kwargs: Any) -> BaseOptimizer:
        return _ProcessIdOptimizer(**kwargs)


def install() -> BaseBindings:
    return BaseBindings(optimizer_providers=(_RemoteProvider(), _PluginProvider()))
