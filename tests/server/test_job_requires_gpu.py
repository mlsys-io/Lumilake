"""POST /jobs/requires-gpu answers whether a submission needs a GPU worker."""

import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from lumilake_server.middleware import TraceIdMiddleware
from lumilake_server.parser.n8n_nodes.constants import N8N_CHAT_TRIGGER
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from tests.support.workflows import compile_all

pytestmark = [pytest.mark.usefixtures("reset_hooks", "anyio_backend")]
_API = ", api: {url: 'https://a.test/v1', authorization: Bearer k}"
_DBLOC = {"type": "db", "table": "t", "column": "c"}
_API_JSON = ', "api": {"url": "https://a.test/v1", "authorization": "Bearer k"}'
_YAML_CHAT = """
name: w
inputs: [T]
ops:
  - {id: Ask, op: LLMChatOp, inputs: [T], messages: [{role: user, content: T}],
     config: {model: m%s}}
"""
_NATIVE_CHAT = (
    '{"inp": {"_op": "InputOp", "_id": "inp", "_inputs": [], "name": "input"},'
    ' "msg": {"_op": "MessageOp", "_id": "msg", "_inputs": ["inp"],'
    ' "messages": [{"role": "user", "content": "hi"}]},'
    ' "ask": {"_op": "LLMChatOp", "_id": "ask", "_inputs": ["msg"],'
    ' "messages": "msg", "config": {"model": "m"%s}}}'
)
_N8N = (
    '{"nodes": [{"parameters": {}, "type": "TYPE", "name": "In", "id": "1",'
    ' "typeVersion": 1}, {"parameters": {"pythonCode": "return \'hi\'"},'
    ' "type": "n8n-nodes-base.code", "name": "Code", "id": "2",'
    ' "typeVersion": 1, "notes": "{\\"is-output\\": true}"}],'
    ' "connections": {"In": {"main":'
    ' [[{"node": "Code", "type": "main", "index": 0}]]}}}'
).replace("TYPE", N8N_CHAT_TRIGGER)
_DYNAMIC = """
name: d
type: dynamic
goal: g
driver: {model: m, api: {url: 'https://p.test/v1', model: p},
         output_location: {type: s3, prefix: out/}}
"""


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    async def _never(**_: Any) -> list[str]:
        raise AssertionError("requires-gpu must not resolve input data")

    server = SimpleNamespace(
        parse_query=compile_all, _runtime_builder=RuntimeGraphBuilder()
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: server),
    )
    monkeypatch.setattr(job_routes_module, "_resolve_input_values", _never)
    app = FastAPI()
    app.state.logger = logging.getLogger("requires_gpu")
    app.add_middleware(TraceIdMiddleware)
    app.include_router(job_routes_module.router)
    return app


async def _ask(app: FastAPI, entries: list[dict[str, Any]], fmt: str) -> httpx.Response:
    headers = {"Authorization": "Bearer token", "Workflow-Format": fmt}
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://t")
    async with client:
        return await client.post(
            "/jobs/requires-gpu", json={"data": entries}, headers=headers
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("fmt", "workflow", "inputs", "gpu"),
    [
        ("yaml", _YAML_CHAT % "", {"T": ["a"]}, True),
        ("yaml", _YAML_CHAT % _API, {"T": ["a"]}, False),
        ("native", _NATIVE_CHAT % "", {"input": ["a"]}, True),
        ("native", _NATIVE_CHAT % _API_JSON, {"input": ["a"]}, False),
        ("n8n", _N8N, {"In": ["a"]}, False),
        ("yaml", _YAML_CHAT % "", {"T": _DBLOC}, True),
    ],
)
async def test_each_format_gets_the_dispatchers_answer(
    app: FastAPI, fmt: str, workflow: str, inputs: dict[str, Any], gpu: bool
) -> None:
    resp = await _ask(app, [{"name": "w", "workflow": workflow, "inputs": inputs}], fmt)
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data["requires_gpu"] is gpu
    assert len(data["gpu_nodes"]) == (1 if gpu else 0)


@pytest.mark.anyio
async def test_a_dynamic_spec_is_refused_with_one_or_two_entries(
    app: FastAPI,
) -> None:
    entry = {"name": "w", "workflow": _DYNAMIC, "inputs": {"S": ["a"]}}
    resp = await _ask(app, [entry], "yaml")
    assert resp.status_code == 422
    assert "no graph before it runs" in resp.json()["detail"]
    resp = await _ask(app, [entry, {**entry, "name": "w2"}], "yaml")
    assert resp.status_code == 422
    assert "exactly one entry" in resp.json()["detail"]
