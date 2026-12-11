"""Optimizer plugin contract: OptimizerProvider, OptimizerHandle, Schedule,
and a generic RemoteOptimizer for HTTP-routed providers."""

from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .data_profile import DataProfileResultRow
from .worker_profile import WorkerProfile

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})

# Set by the server's auth middleware; read by RemoteOptimizer to
# forward the caller's bearer to the upstream optimizer service.
runtime_token_var: ContextVar[str | None] = ContextVar(
    "lumilake_runtime_token", default=None
)


def validate_remote_url(base_url: str) -> str:
    """Return ``base_url`` stripped and trailing-slash-trimmed, after
    enforcing the scheme rule: ``https://`` is always accepted; ``http://``
    is accepted only when the host resolves to a loopback literal."""
    url = base_url.strip()
    if not url:
        raise ValueError("base_url must be non-empty.")
    parsed = urlparse(url)
    if parsed.scheme == "https":
        return url.rstrip("/")
    if parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS:
        return url.rstrip("/")
    raise ValueError(
        "base_url must use https:// (or http:// for loopback only). "
        f"Got: {parsed.scheme}://{parsed.hostname}"
    )


class Schedule(BaseModel):
    """One schedule: the node ids each worker runs."""

    model_config = ConfigDict(frozen=True)

    worker_assignment: dict[str, list[str]] = Field(default_factory=dict)


@runtime_checkable
class OptimizerHandle(Protocol):
    def generate_schedule(
        self,
        graph: Any,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule: ...


@runtime_checkable
class OptimizerProvider(Protocol):
    """Plugin hook contributing optimizer types beyond the built-in registry.

    Names from ``list_optimizers()`` are compared case-insensitively. See
    ``docs/PLUGINS.md`` for an example."""

    def list_optimizers(self) -> list[str]: ...

    def create_optimizer(
        self, optimizer_type: str, **kwargs: Any
    ) -> OptimizerHandle: ...


class RemoteOptimizer:
    """OptimizerHandle that POSTs to a remote schedule-protocol endpoint.

    URL must be ``https://`` (or ``http://`` for loopback)."""

    def __init__(
        self,
        *,
        base_url: str,
        optimizer_type: str,
        http_timeout_seconds: float | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if not optimizer_type:
            raise ValueError("RemoteOptimizer requires optimizer_type")
        self._base_url = validate_remote_url(base_url)
        self._optimizer_type = optimizer_type
        self._http_timeout_seconds = http_timeout_seconds

    def generate_schedule(
        self,
        graph: Any,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        serialize = getattr(graph, "serialize", None)
        if not callable(serialize):
            raise TypeError(
                "RemoteOptimizer.generate_schedule expects graph.serialize()"
            )
        request_body = {
            "graph": serialize(),
            "worker_names": worker_names,
            "worker_profiles": {
                worker: profile.model_dump(mode="json")
                for worker, profile in worker_profiles.items()
            },
            "data_profile_results": (
                None
                if data_profile_results is None
                else {
                    key: [row.model_dump(mode="json") for row in rows]
                    for key, rows in data_profile_results.items()
                }
            ),
            "optimizer_type": self._optimizer_type,
        }
        headers: dict[str, str] = {"Content-Type": "application/json"}
        bearer = runtime_token_var.get()
        if bearer is not None:
            headers["Authorization"] = f"Bearer {bearer}"
        response = httpx.post(
            f"{self._base_url}/api/v1/optimizer/schedule",
            json=request_body,
            headers=headers,
            timeout=self._http_timeout_seconds,
        )
        response.raise_for_status()
        try:
            return Schedule.model_validate(response.json())
        except ValidationError as exc:
            raise RuntimeError(
                "Remote optimizer response missing worker_assignment dict"
            ) from exc
