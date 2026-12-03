"""Preview plans a message chain that reads an ``HttpFetchOp``.

An LLM op whose message chain traces through a fetch used to fail the runtime
graph build with an unhandled ``NotImplementedError`` and answer HTTP 500. The
fetch lowers to a node every other consumer reads, so the preview must plan the
graph.
"""

import logging
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from lumid_hooks import PrincipalContext, ResourceRef
from support.runtime_server import make_server

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_hook import GpuDevice, WorkerGpu, WorkerProfile
from lumilake_server import hooks
from lumilake_server.middleware import TraceIdMiddleware
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.runtime.server import LumilakeServer
from lumilake_server.utils.job_storage import InMemoryJobStorage

_DEMO_PRINCIPAL = PrincipalContext(
    principal_id="alice",
    org_id="demo",
    external_id="alice@example.com",
    principal_type="user",
    scopes=["admin"],
)


class _AllowAllIdentity:
    name = "test.identity"

    async def resolve(
        self, token: str, logger: logging.Logger
    ) -> PrincipalContext | None:
        return _DEMO_PRINCIPAL.model_copy(deep=True) if token == "token" else None


class _AllowAllPermissions:
    name = "test.permissions"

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
        return None


_FETCH_FLEET_CHAIN = """
inputs:
  city: [Singapore]
ops:
- id: a
  op: HttpFetchOp
  inputs: [city]
  method: GET
  query: city
  url: https://geocoding-api.open-meteo.com/v1/search?name={query}&count=1
- id: p
  op: LambdaOp
  inputs: [a]
  fn_name: f
  code: "def f(inputs):\\n    return str(inputs[0])[:80]\\n"
- id: advise
  op: LLMChatOp
  inputs: [p]
  config: {model: meta-llama/Llama-3.1-8B-Instruct}
  messages: [{role: user, content: p}]
outputs:
- {name: advise, ref: advise}
"""

_FETCH_API_CHAIN = """
inputs:
  city: [Singapore]
ops:
- id: geo
  op: HttpFetchOp
  inputs: [city]
  query: city
  url: https://geocoding-api.open-meteo.com/v1/search?name={query}&count=1
- id: say
  op: LLMChatOp
  inputs: [geo]
  messages:
  - {role: user, content: geo}
  config:
    model: qwen3.8-27b
    max_tokens: 32
    api:
      url: http://fixture.test/v1/chat/completions
      authorization: Bearer fixture
outputs:
- {name: say, ref: say}
"""


@pytest.fixture(autouse=True)
def _reset_hook_state() -> Iterator[None]:
    hooks.IDENTITY_PROVIDERS.clear()
    hooks.SUBMISSION_GUARDS.clear()
    hooks.USAGE_SINKS.clear()
    hooks.PERMISSION_CHECKERS.clear()
    hooks.RESOURCE_REGISTRARS.clear()
    hooks.IDENTITY_PROVIDERS.append(_AllowAllIdentity())
    hooks.PERMISSION_CHECKERS.append(_AllowAllPermissions())
    yield
    hooks.IDENTITY_PROVIDERS.clear()
    hooks.SUBMISSION_GUARDS.clear()
    hooks.USAGE_SINKS.clear()
    hooks.PERMISSION_CHECKERS.clear()
    hooks.RESOURCE_REGISTRARS.clear()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> LumilakeServer:
    instance = make_server()

    async def _workers(
        _runtime_graph: Any, _hardware: Any = None
    ) -> tuple[list[str], dict[str, WorkerProfile]]:
        return ["cpu-worker", "gpu-worker"], {
            "cpu-worker": WorkerProfile(
                supported_task_types=frozenset({"api", "python"})
            ),
            "gpu-worker": WorkerProfile(
                supported_task_types=frozenset({"api", "inference", "python"}),
                gpu=WorkerGpu(devices=(GpuDevice(),)),
            ),
        }

    monkeypatch.setattr(instance, "_select_preview_workers_and_profiles", _workers)
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: instance),
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_instance",
        classmethod(lambda cls: instance),
    )
    return instance


@pytest.fixture
def app(server: LumilakeServer, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    storage = InMemoryJobStorage()
    job_storage_module._job_storage = storage
    job_routes_module.jobs.clear()
    job_routes_module._job_storage = storage
    monkeypatch.setattr(job_routes_module.envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
    application = FastAPI()
    application.state.logger = logging.getLogger("test.preview_http_fetch")
    application.state.background_tasks = set()
    application.add_middleware(TraceIdMiddleware)
    application.include_router(job_routes_module.router)
    return application


def _preview_body(workflow: str) -> dict[str, Any]:
    return {
        "data": [{"name": "w", "workflow": workflow, "inputs": {"city": ["Singapore"]}}]
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    "workflow", [_FETCH_FLEET_CHAIN, _FETCH_API_CHAIN], ids=["fleet", "api"]
)
async def test_preview_plans_a_chat_that_reads_an_http_fetch(
    app: FastAPI, workflow: str
) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs/preview",
            json=_preview_body(workflow),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    # The fetch and the chat both run: the merged plan carries both nodes.
    assert data["runtime_graph_node_counts"] == {"w": 2}
    assert len(data["worker_assignment"]) == 2
