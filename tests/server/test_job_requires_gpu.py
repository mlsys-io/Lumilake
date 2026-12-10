"""POST /jobs/requires-gpu answers whether a submission needs a GPU worker.

It reads the same payload as POST /jobs, through the production parser and
runtime graph builder, and never resolves data or calls the runtime.
"""

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, HTTPException, status
from lumid_hooks import PrincipalContext, ResourceRef

from lumilake_server import hooks
from lumilake_server.graphs import CompiledGraph
from lumilake_server.middleware import TraceIdMiddleware
from lumilake_server.parser.common import ParsedGraph
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from tests.support.workflows import compile_all

pytestmark = [
    pytest.mark.usefixtures("reset_hooks"),
    pytest.mark.usefixtures("anyio_backend"),
]

_TEMPLATES = Path(__file__).resolve().parents[2] / "examples" / "templates"

_LOCAL_CHAT = """
name: w
inputs: [Topic]
ops:
  - {id: Prep, op: LambdaOp, inputs: [Topic], fn_name: f,
     code: "def f(row):\\n    return row[0]"}
  - {id: Ask, op: LLMChatOp, inputs: [Prep],
     messages: [{role: user, content: Prep}], config: {model: Qwen/Qwen3-8B}}
outputs: [{name: reply, ref: Ask}]
"""
_API_CHAT = """
name: w
inputs: [Topic]
ops:
  - {id: Ask, op: LLMChatOp, inputs: [Topic],
     messages: [{role: user, content: Topic}],
     config: {model: Qwen/Qwen3-8B,
              api: {url: "https://api.example.com/v1/chat/completions",
                    authorization: "Bearer caller-key"}}}
outputs: [{name: reply, ref: Ask}]
"""


def _native_chat(api: bool) -> str:
    config: dict[str, Any] = {"model": "Qwen/Qwen3-8B"}
    if api:
        config["api"] = {
            "url": "https://api.example.com/v1/chat/completions",
            "authorization": "Bearer caller-key",
        }
    return json.dumps(
        {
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
            "msg": {
                "_op": "MessageOp",
                "_id": "msg",
                "_max_iter": None,
                "_inputs": ["inp"],
                "messages": [{"role": "user", "content": "hello"}],
            },
            "inp": {
                "_op": "InputOp",
                "_id": "inp",
                "_max_iter": None,
                "_inputs": [],
                "name": "input",
            },
        }
    )


class _GraphServer:
    """The production graph compiler and runtime builder, and no runtime."""

    is_started = True

    def __init__(self) -> None:
        self._runtime_builder = RuntimeGraphBuilder()

    def parse_query(
        self, graph_specs: dict[str, ParsedGraph]
    ) -> dict[str, CompiledGraph]:
        return compile_all(graph_specs)


class _DenyAll:
    name = "test.deny"

    async def accessible_ids(
        self,
        principal: PrincipalContext,
        kind: str,
        action: str,
        logger: logging.Logger,
    ) -> frozenset[str] | None:
        return None

    async def require(
        self,
        principal: PrincipalContext,
        resource: ResourceRef,
        action: str,
        logger: logging.Logger,
    ) -> None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="denied")


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    server = _GraphServer()
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: server),
    )

    async def _no_data_resolution(**_: Any) -> list[str]:
        raise AssertionError("requires-gpu must not resolve input data")

    monkeypatch.setattr(job_routes_module, "_resolve_input_values", _no_data_resolution)
    application = FastAPI()
    application.state.logger = logging.getLogger("test.requires_gpu")
    application.add_middleware(TraceIdMiddleware)
    application.include_router(job_routes_module.router)
    return application


async def _ask(
    app: FastAPI,
    workflow: str,
    workflow_format: str,
    inputs: dict[str, Any] | None = None,
) -> httpx.Response:
    entry = {"name": "w", "workflow": workflow, "inputs": inputs or {"Topic": ["a"]}}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        return await c.post(
            "/jobs/requires-gpu",
            json={"data": [entry]},
            headers={
                "Authorization": "Bearer token",
                "Workflow-Format": workflow_format,
            },
        )


@pytest.mark.anyio
async def test_a_local_model_step_needs_a_gpu_and_is_named(app: FastAPI) -> None:
    resp = await _ask(app, _LOCAL_CHAT, "yaml")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["data"]["requires_gpu"] is True
    gpu_nodes = body["data"]["gpu_nodes"]
    assert len(gpu_nodes) == 1
    assert "Ask" in gpu_nodes[0]
    assert not any("Prep" in node for node in gpu_nodes)


@pytest.mark.anyio
async def test_an_api_model_step_runs_on_cpu(app: FastAPI) -> None:
    resp = await _ask(app, _API_CHAT, "yaml")
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"] == {"requires_gpu": False, "gpu_nodes": []}


@pytest.mark.anyio
@pytest.mark.parametrize(("api", "requires_gpu"), [(False, True), (True, False)])
async def test_a_native_graph_is_classified(
    app: FastAPI, api: bool, requires_gpu: bool
) -> None:
    resp = await _ask(app, _native_chat(api), "native", {"input": ["hello"]})
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["requires_gpu"] is requires_gpu


@pytest.mark.anyio
async def test_an_n8n_export_is_classified(app: FastAPI) -> None:
    workflow = (_TEMPLATES / "n8n" / "lambda-json-rows.json").read_text()
    resp = await _ask(app, workflow, "n8n", {"Orders": ['{"id": 1, "lines": []}']})
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"] == {"requires_gpu": False, "gpu_nodes": []}


@pytest.mark.anyio
async def test_location_and_long_inputs_are_not_resolved(app: FastAPI) -> None:
    """A db location and a long list both stand in as one row; the app fixture
    fails the test if any input is resolved."""
    resp = await _ask(
        app,
        _LOCAL_CHAT,
        "yaml",
        {"Topic": {"type": "db", "table": "t", "column": "c"}},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["requires_gpu"] is True
    resp = await _ask(app, _API_CHAT, "yaml", {"Topic": [str(i) for i in range(500)]})
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["requires_gpu"] is False


@pytest.mark.anyio
async def test_an_unparseable_workflow_is_refused(app: FastAPI) -> None:
    resp = await _ask(app, "ops: [{id: X, op: NoSuchOp}]", "yaml")
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_the_job_write_permission_is_required(app: FastAPI) -> None:
    hooks.PERMISSION_CHECKERS.clear()
    hooks.PERMISSION_CHECKERS.append(_DenyAll())
    resp = await _ask(app, _LOCAL_CHAT, "yaml")
    assert resp.status_code == 403
