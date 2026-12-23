"""Tests for Traces (sync) + AsyncTraces."""

import httpx
import pytest
import respx

from lumilake import AsyncTraces, BaseAsyncClient, BaseClient, Traces
from lumilake.errors import NotFoundError


@pytest.fixture
def traces(http: BaseClient) -> Traces:
    return Traces(http)


@pytest.fixture
def async_traces(async_http: BaseAsyncClient) -> AsyncTraces:
    return AsyncTraces(async_http)


def test_list_all_raises_on_replayed_cursor(traces: Traces, base_url: str) -> None:
    with respx.mock(base_url=base_url) as mocked:
        mocked.get("/api/v1/traces").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "data": {
                            "items": [{"id": "t-0"}],
                            "next_cursor": "stuck",
                        }
                    },
                ),
                httpx.Response(
                    200,
                    json={
                        "data": {
                            "items": [{"id": "t-1"}],
                            "next_cursor": "stuck",
                        }
                    },
                ),
            ]
        )
        with pytest.raises(RuntimeError, match="replayed cursor"):
            list(traces.list_all(page_size=1))


@pytest.mark.asyncio
async def test_async_list_all_raises_on_replayed_cursor(
    async_traces: AsyncTraces, base_url: str
) -> None:
    with respx.mock(base_url=base_url) as mocked:
        mocked.get("/api/v1/traces").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "data": {
                            "items": [{"id": "t-0"}],
                            "next_cursor": "stuck",
                        }
                    },
                ),
                httpx.Response(
                    200,
                    json={
                        "data": {
                            "items": [{"id": "t-1"}],
                            "next_cursor": "stuck",
                        }
                    },
                ),
            ]
        )
        with pytest.raises(RuntimeError, match="replayed cursor"):
            async for _ in async_traces.list_all(page_size=1):
                pass
        await async_traces._client.close()


def test_fetch_streams_job_span_rows(traces: Traces, base_url: str) -> None:
    body = '{"name": "job", "n": 1}\n\n{"name": "task", "n": 2}\n'
    with respx.mock(base_url=base_url) as mocked:
        route = mocked.get("/api/v1/trace/jobs/req-1/spans").mock(
            return_value=httpx.Response(
                200,
                text=body,
                headers={"Content-Type": "application/x-ndjson"},
            )
        )
        rows = list(traces.fetch("req-1"))
    assert route.called
    assert [row["name"] for row in rows] == ["job", "task"]


@pytest.mark.asyncio
async def test_async_fetch_streams_job_span_rows(
    async_traces: AsyncTraces, base_url: str
) -> None:
    body = '{"name": "job", "n": 1}\n{"name": "task", "n": 2}\n'
    with respx.mock(base_url=base_url) as mocked:
        route = mocked.get("/api/v1/trace/jobs/req-2/spans").mock(
            return_value=httpx.Response(200, text=body)
        )
        rows = [row async for row in async_traces.fetch("req-2")]
    assert route.called
    assert [row["name"] for row in rows] == ["job", "task"]


def test_fetch_raises_on_missing_job(traces: Traces, base_url: str) -> None:
    with respx.mock(base_url=base_url) as mocked:
        mocked.get("/api/v1/trace/jobs/req-gone/spans").mock(
            return_value=httpx.Response(404, json={"detail": "job not found"})
        )
        with pytest.raises(NotFoundError):
            list(traces.fetch("req-gone"))
