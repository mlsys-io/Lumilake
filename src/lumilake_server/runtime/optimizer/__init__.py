"""Built-in optimizer registry: ``halo`` and ``topological-sort``.

Requests pick a type via the job's ``optimizer`` field; omitting it falls
back to ``LUMILAKE_DEFAULT_OPTIMIZER``. Plugins extend via
``OPTIMIZER_PROVIDERS``.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from lumilake import envs
from lumilake.log import Logger, LogLevel
from lumilake_hook import (
    DataProfileResultRow,
    OptimizerHandle,
    OptimizerProvider,
    Schedule,
    WorkerProfile,
)
from lumilake_server.hooks.optimizer_providers import OPTIMIZER_PROVIDERS
from lumilake_server.runtime.runtime_graph import RuntimeGraph

from .base import BaseOptimizer
from .halo import HaloOptimizer
from .remote import RemoteOptimizer
from .topological_sort import TopologicalSortOptimizer

OPTIMIZER_TYPES: dict[str, type[BaseOptimizer]] = {
    "halo": HaloOptimizer,
    "topological-sort": TopologicalSortOptimizer,
}


class _ProviderHandleAdapter(BaseOptimizer):
    """A provider handle that is not a BaseOptimizer, wrapped as one.

    The schedule call delegates to the handle in the warm optimizer process,
    keyed by the requested registered type name.
    """

    def __init__(
        self,
        handle: OptimizerHandle,
        optimizer_type: str,
        logger: Logger | None = None,
        log_level: LogLevel | None = None,
    ) -> None:
        super().__init__(logger=logger, log_level=log_level)
        self._handle = handle
        self.bind_optimizer_type(optimizer_type)

    def generate_schedule(
        self,
        graph: RuntimeGraph,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        return self._handle.generate_schedule(
            graph, worker_names, worker_profiles, data_profile_results
        )


def create_optimizer(
    optimizer_type: str | None = None,
    *,
    logger: Logger | None = None,
    log_level: LogLevel | None = None,
    **kwargs: Any,
) -> BaseOptimizer:
    """Return an optimizer instance, falling through to registered providers."""
    if optimizer_type is None:
        optimizer_type = envs.LUMILAKE_DEFAULT_OPTIMIZER
    optimizer_type = optimizer_type.lower()
    if logger is not None:
        kwargs["logger"] = logger
    if log_level is not None:
        kwargs["log_level"] = log_level

    if optimizer_type in OPTIMIZER_TYPES:
        optimizer = OPTIMIZER_TYPES[optimizer_type](**kwargs)
        optimizer.bind_optimizer_type(optimizer_type)
        return optimizer

    for provider in OPTIMIZER_PROVIDERS:
        provider_names = provider.list_optimizers()
        lower_to_original = {name.lower(): name for name in provider_names}
        if optimizer_type in lower_to_original:
            handle = provider.create_optimizer(
                lower_to_original[optimizer_type], **kwargs
            )
            if isinstance(handle, BaseOptimizer):
                handle.bind_optimizer_type(optimizer_type)
                return handle
            return _ProviderHandleAdapter(
                handle,
                optimizer_type,
                logger=logger,
                log_level=log_level,
            )

    remote_types: list[str] = []
    for p in OPTIMIZER_PROVIDERS:
        remote_types.extend(p.list_optimizers())
    raise ValueError(
        f"Unknown optimizer type '{optimizer_type}'. "
        f"Local: {sorted(OPTIMIZER_TYPES)}. "
        f"Provider-advertised: {sorted(set(remote_types))}."
    )


__all__ = [
    "BaseOptimizer",
    "HaloOptimizer",
    "OPTIMIZER_PROVIDERS",
    "OPTIMIZER_TYPES",
    "OptimizerProvider",
    "RemoteOptimizer",
    "TopologicalSortOptimizer",
    "create_optimizer",
]
