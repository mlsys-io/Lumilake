"""RemoteOptimizer: delegates schedule generation to an external service.

Not registered in ``OPTIMIZER_TYPES``; contributed via an ``OptimizerProvider`` plugin.
Misconfiguration (missing URL or optimizer_type) raises at construction so it surfaces
at plugin-load time. URL must use ``https://``; ``http://`` only for loopback
(``localhost``, ``127.0.0.1``, ``::1``).
"""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from lumilake import envs
from lumilake_hook import DataProfileResultRow, WorkerProfile, validate_remote_url
from lumilake_server.hooks.security import runtime_token_var
from lumilake_server.runtime.optimizer.base import BaseOptimizer, Schedule
from lumilake_server.runtime.optimizer.process import optimizer_call_timeout_s
from lumilake_server.runtime.optimizer.schemas import ScheduleRequest, ScheduleResponse
from lumilake_server.runtime.runtime_graph import RuntimeGraph


@dataclass(frozen=True, slots=True)
class _ScheduleRequest:
    url: str
    body: str
    headers: dict[str, str]
    timeout: float


class RemoteOptimizer(BaseOptimizer):
    """Optimizer that POSTs to a remote schedule-protocol endpoint."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        optimizer_type: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        url = (base_url or envs.LUMILAKE_REMOTE_OPTIMIZER_URL).strip()
        if not url:
            raise ValueError(
                "RemoteOptimizer requires LUMILAKE_REMOTE_OPTIMIZER_URL to be set."
            )
        self._base_url = validate_remote_url(url)

        if optimizer_type is None:
            raise ValueError(
                "RemoteOptimizer requires optimizer_type "
                "(e.g. RemoteOptimizer(optimizer_type='halo-greedy'))."
            )
        self._optimizer_type = optimizer_type

    def _prepare_request(
        self,
        graph: RuntimeGraph,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> _ScheduleRequest:
        gpu_python_nodes = sorted(
            node_id
            for node_id, op in graph.nodes.items()
            if op.data_spec.gpu_request is not None
        )
        if gpu_python_nodes:
            raise ValueError(
                f"Graph has GPU python step node(s) {gpu_python_nodes}, but a remote"
                " optimizer cannot place them; run the job under HALO or"
                " topological-sort."
            )
        request = ScheduleRequest(
            graph=graph,
            worker_names=worker_names,
            worker_profiles=worker_profiles,
            data_profile_results=data_profile_results,
            optimizer_type=self._optimizer_type,
        )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        bearer = runtime_token_var.get()
        if bearer is not None:
            headers["Authorization"] = f"Bearer {bearer}"

        timeout = envs.LUMILAKE_HTTP_TIMEOUT_SECONDS
        url = f"{self._base_url}/api/v1/optimizer/schedule"
        return _ScheduleRequest(
            url=url,
            body=request.model_dump_json(),
            headers=headers,
            timeout=timeout,
        )

    @staticmethod
    def _parse_response(response: httpx.Response) -> Schedule:
        response.raise_for_status()
        resp = ScheduleResponse.model_validate(response.json())
        return Schedule(worker_assignment=resp.worker_assignment)

    def generate_schedule(
        self,
        graph: RuntimeGraph,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        prepared = self._prepare_request(
            graph, worker_names, worker_profiles, data_profile_results
        )
        response = httpx.post(
            prepared.url,
            content=prepared.body,
            headers=prepared.headers,
            timeout=prepared.timeout,
        )
        return self._parse_response(response)

    async def generate_schedule_async(
        self,
        graph: RuntimeGraph,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        prepared = self._prepare_request(
            graph, worker_names, worker_profiles, data_profile_results
        )
        timeout_s = optimizer_call_timeout_s()
        try:
            async with asyncio.timeout(timeout_s):
                async with httpx.AsyncClient(timeout=prepared.timeout) as client:
                    response = await client.post(
                        prepared.url,
                        content=prepared.body,
                        headers=prepared.headers,
                    )
        except TimeoutError as exc:
            raise RuntimeError(
                f"Optimizer schedule call timed out after {timeout_s:.1f}s"
            ) from exc
        return self._parse_response(response)
