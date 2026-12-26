"""Execution traces — list traces (optionally filtered by job_id) and
fetch a single trace's full payload. Traces capture per-op metrics +
inputs / outputs for a job's runtime DAG.
"""

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

from lumilake._base_client import _raise_for_status, unwrap
from lumilake.resources._base import AsyncResource, SyncResource


def _items(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict) and "items" in data:
        return list(data["items"])
    return list(data) if isinstance(data, list) else []


def _next_cursor(data: Any) -> str | None:
    if isinstance(data, dict):
        cursor = data.get("next_cursor")
        if isinstance(cursor, str) and cursor:
            return cursor
    return None


def _list_params(
    job_id: str | None,
    limit: int | None,
    cursor: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if job_id is not None:
        params["job_id"] = job_id
    if limit is not None:
        params["limit"] = limit
    if cursor is not None:
        params["cursor"] = cursor
    return params


def _request_kwargs(timeout: float | None) -> dict[str, Any]:
    if timeout is None:
        return {}
    return {"timeout": timeout}


class Traces(SyncResource):
    def list(
        self,
        *,
        job_id: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        return _items(
            unwrap(
                self._client.get(
                    "/traces",
                    params=_list_params(job_id, limit),
                    **_request_kwargs(timeout),
                )
            )
        )

    def list_all(
        self,
        *,
        job_id: str | None = None,
        page_size: int | None = None,
        timeout: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Iterate through every trace, traversing pagination cursors."""
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            payload = unwrap(
                self._client.get(
                    "/traces",
                    params=_list_params(job_id, page_size, cursor),
                    **_request_kwargs(timeout),
                )
            )
            yield from _items(payload)
            cursor = _next_cursor(payload)
            if not cursor:
                return
            if cursor in seen_cursors:
                raise RuntimeError(
                    f"server replayed cursor {cursor!r}; aborting pagination"
                )
            seen_cursors.add(cursor)

    def get(self, trace_id: str, *, timeout: float | None = None) -> dict[str, Any]:
        return unwrap(
            self._client.get(f"/traces/{trace_id}", **_request_kwargs(timeout))
        )

    def fetch(
        self, job_id: str, *, timeout: float | None = None
    ) -> Iterator[dict[str, Any]]:
        """Yield a job's span rows: Lumilake spans, dynamic children, FlowMesh spans."""
        url = f"{self._client.base_url.rstrip('/')}/api/v1/trace/jobs/{job_id}/spans"
        headers = {"Accept": "application/x-ndjson"}
        if self._client.api_key:
            headers["Authorization"] = f"Bearer {self._client.api_key}"
        with self._client._http.stream(
            "GET", url, headers=headers, **_request_kwargs(timeout)
        ) as response:
            if response.status_code >= 400:
                response.read()
            _raise_for_status(response, url)
            for raw_line in response.iter_lines():
                raw_line = raw_line.strip()
                if raw_line:
                    yield json.loads(raw_line)


class AsyncTraces(AsyncResource):
    async def list(
        self,
        *,
        job_id: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        response = await self._client.get(
            "/traces",
            params=_list_params(job_id, limit),
            **_request_kwargs(timeout),
        )
        return _items(unwrap(response))

    async def list_all(
        self,
        *,
        job_id: str | None = None,
        page_size: int | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            response = await self._client.get(
                "/traces",
                params=_list_params(job_id, page_size, cursor),
                **_request_kwargs(timeout),
            )
            payload = unwrap(response)
            for item in _items(payload):
                yield item
            cursor = _next_cursor(payload)
            if not cursor:
                return
            if cursor in seen_cursors:
                raise RuntimeError(
                    f"server replayed cursor {cursor!r}; aborting pagination"
                )
            seen_cursors.add(cursor)

    async def get(
        self, trace_id: str, *, timeout: float | None = None
    ) -> dict[str, Any]:
        response = await self._client.get(
            f"/traces/{trace_id}", **_request_kwargs(timeout)
        )
        return unwrap(response)

    async def fetch(
        self, job_id: str, *, timeout: float | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield a job's span rows: Lumilake spans, dynamic children, FlowMesh spans."""
        url = f"{self._client.base_url.rstrip('/')}/api/v1/trace/jobs/{job_id}/spans"
        headers = {"Accept": "application/x-ndjson"}
        if self._client.api_key:
            headers["Authorization"] = f"Bearer {self._client.api_key}"
        async with self._client._http.stream(
            "GET", url, headers=headers, **_request_kwargs(timeout)
        ) as response:
            if response.status_code >= 400:
                await response.aread()
            _raise_for_status(response, url)
            async for raw_line in response.aiter_lines():
                raw_line = raw_line.strip()
                if raw_line:
                    yield json.loads(raw_line)
