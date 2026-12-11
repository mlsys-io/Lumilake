"""POST /jobs/requires-gpu answers whether a submission needs a GPU worker.

It reads the same payload as POST /jobs, through the production parser and
runtime graph builder, and never resolves data or calls the runtime.
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml
from fastapi import FastAPI

from lumilake_server.middleware import TraceIdMiddleware
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from tests.support.workflows import compile_all

pytestmark = [
    pytest.mark.usefixtures("reset_hooks"),
    pytest.mark.usefixtures("anyio_backend"),
]

_N8N = (
    Path(__file__).resolve().parents[2] / "examples/templates/n8n/lambda-json-rows.json"
)


def _chat(api: bool) -> str:
    """A one-step chat workflow, over a local model or a caller's API."""
    config: dict[str, Any] = {"model": "Qwen/Qwen3-8B"}
    if api:
        config["api"] = {
            "url": "https://api.example.com/v1",
            "authorization": "Bearer k",
        }
    ops = [
        {
            "id": "Ask",
            "op": "LLMChatOp",
            "inputs": ["Topic"],
            "config": config,
            "messages": [{"role": "user", "content": "Topic"}],
        }
    ]
    return yaml.safe_dump(
        {
            "name": "w",
            "inputs": ["Topic"],
            "ops": ops,
            "outputs": [{"name": "reply", "ref": "Ask"}],
        }
    )


def _native(api: bool) -> str:
    """The same chat as a native graph payload."""
    config: dict[str, Any] = {"model": "m"}
    if api:
        config["api"] = {
            "url": "https://api.example.com/v1",
            "authorization": "Bearer k",
        }
    nodes = {
        "inp": {
            "_op": "InputOp",
            "_id": "inp",
            "_max_iter": None,
            "_inputs": [],
            "name": "input",
        },
        "msg": {
            "_op": "MessageOp",
            "_id": "msg",
            "_max_iter": None,
            "_inputs": ["inp"],
            "messages": [{"role": "user", "content": "hello"}],
        },
        "ask": {
            "_op": "LLMChatOp",
            "_id": "ask",
            "_max_iter": None,
            "_inputs": ["msg"],
            "messages": "msg",
            "config": config,
            "return_history": False,
            "cacheable": False,
        },
    }
    return json.dumps(nodes)


_DYNAMIC = yaml.safe_dump(
    {
        "name": "d",
        "type": "dynamic",
        "goal": "g",
        "driver": {
            "model": "Qwen/Qwen3-8B",
            "max_rounds": 2,
            "output_location": {"type": "s3", "prefix": "out/"},
            "api": {"url": "https://planner.test/v1", "model": "p"},
        },
    }
)


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    async def _no_resolution(**_: Any) -> list[str]:
        raise AssertionError("requires-gpu must not resolve input data")

    server = SimpleNamespace(
        parse_query=compile_all, _runtime_builder=RuntimeGraphBuilder()
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: server),
    )
    monkeypatch.setattr(job_routes_module, "_resolve_input_values", _no_resolution)
    application = FastAPI()
    application.state.logger = logging.getLogger("test.requires_gpu")
    application.add_middleware(TraceIdMiddleware)
    application.include_router(job_routes_module.router)
    return application


async def _ask(app: FastAPI, entries: list[dict[str, Any]], fmt: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        headers = {"Authorization": "Bearer token", "Workflow-Format": fmt}
        return await c.post(
            "/jobs/requires-gpu", json={"data": entries}, headers=headers
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("fmt", "workflow", "inputs", "requires_gpu"),
    [
        ("yaml", _chat(False), {"Topic": ["a"]}, True),
        ("yaml", _chat(True), {"Topic": ["a"]}, False),
        ("native", _native(False), {"input": ["hello"]}, True),
        ("native", _native(True), {"input": ["hello"]}, False),
        ("n8n", _N8N.read_text(), {"Orders": ['{"id": 1, "lines": []}']}, False),
        (
            "yaml",
            _chat(False),
            {"Topic": {"type": "db", "table": "t", "column": "c"}},
            True,
        ),
        ("yaml", _chat(True), {"Topic": [str(i) for i in range(500)]}, False),
    ],
)
async def test_each_format_gets_the_dispatchers_answer(
    app: FastAPI, fmt: str, workflow: str, inputs: dict[str, Any], requires_gpu: bool
) -> None:
    """A location and a long list both stand in as one row: no input is resolved."""
    resp = await _ask(app, [{"name": "w", "workflow": workflow, "inputs": inputs}], fmt)
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data["requires_gpu"] is requires_gpu
    assert len(data["gpu_nodes"]) == (1 if requires_gpu else 0)


@pytest.mark.anyio
async def test_an_api_driven_dynamic_workflow_is_refused(app: FastAPI) -> None:
    resp = await _ask(
        app, [{"name": "w", "workflow": _DYNAMIC, "inputs": {"Symbols": ["a"]}}], "yaml"
    )
    assert resp.status_code == 422
    assert "no graph before it runs" in resp.json()["detail"]


@pytest.mark.anyio
async def test_a_two_entry_dynamic_body_is_refused(app: FastAPI) -> None:
    entry = {"name": "w", "workflow": _DYNAMIC, "inputs": {"Symbols": ["a"]}}
    resp = await _ask(app, [entry, {**entry, "name": "w2"}], "yaml")
    assert resp.status_code == 422
    assert "exactly one entry" in resp.json()["detail"]
