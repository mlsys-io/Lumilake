"""A job that is not sliced accepts an input column of its own length."""

import logging
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from lumid_hooks import PrincipalContext

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server import hooks
from lumilake_server.graphs import Graph
from lumilake_server.middleware import TraceIdMiddleware
from lumilake_server.routes import jobs
from lumilake_server.runtime.protocol import LumilakeResponse
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from lumilake_server.utils.job_storage import InMemoryJobStorage

_HEAD = "name: w\ninputs: {unit: [], settings: []}\nops:\n  - {id: Out, op: LambdaOp, "
_TAIL = "}\noutputs: [{name: rows, ref: Out}]"
_OPS = {
    "cross": "mode: list, inputs: [unit, settings], fn_name: f,"
    ' code: "def f(c):\\n    return c[0]"',
    "zip": 'inputs: [unit, settings], fn_name: f, code: "def f(r):\\n    return r"',
    "short": 'inputs: [settings], fn_name: f, code: "def f(r):\\n    return r[0]"',
}


class _Server:
    is_started = True

    def __init__(self) -> None:
        self._runtime_builder = RuntimeGraphBuilder()
        self.runtime_manager = self

    def parse_query(self, specs: dict[str, Any]) -> dict[str, Any]:
        return {
            n: Graph.from_json(s["graph"]).compile(**s["inputs"])
            for n, s in specs.items()
        }

    def set_data_credential(self, *_: Any) -> None: ...

    async def execute(self, *_: Any, **__: Any) -> LumilakeResponse:
        return LumilakeResponse(outputs={})


class _Hooks:
    name = "t"

    async def resolve(self, *_: Any) -> PrincipalContext:
        return PrincipalContext(
            principal_id="a",
            org_id="d",
            external_id="e",
            principal_type="user",
            scopes=["admin"],
        )

    async def accessible_ids(self, *_: Any) -> None: ...

    async def require(self, *_: Any) -> None: ...


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Iterator[FastAPI]:
    hooks.IDENTITY_PROVIDERS.append(_Hooks())
    hooks.PERMISSION_CHECKERS.append(_Hooks())
    jobs._job_storage = job_storage_module._job_storage = InMemoryJobStorage()
    jobs.jobs.clear()
    monkeypatch.setattr(
        jobs.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _Server()),
    )
    monkeypatch.setattr(jobs, "_any_graph_requires_gpu", lambda s, g: False)

    async def _noop(*_: Any, **__: Any) -> None: ...

    monkeypatch.setattr(jobs, "_run_job", _noop)
    application = FastAPI()
    application.state.logger = logging.getLogger("t")
    application.state.background_tasks = set()
    application.add_middleware(TraceIdMiddleware)
    application.include_router(jobs.router)
    yield application
    hooks.IDENTITY_PROVIDERS.clear()
    hooks.PERMISSION_CHECKERS.clear()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("kind", "batch", "status", "detail"),
    [
        ("cross", 3, 200, ""),
        ("cross", 1, 422, "must match or be a single value"),
        ("zip", 3, 422, "combines inputs of different row counts"),
        ("short", 3, 422, "carries 2 row"),
    ],
)
async def test_submit(
    app: FastAPI, kind: str, batch: int, status: int, detail: str
) -> None:
    body = {
        "data": [
            {
                "name": "w",
                "workflow": _HEAD + _OPS[kind] + _TAIL,
                "inputs": {"unit": ["a", "b", "c"], "settings": ["0", "1"]},
                "input_batch_size": batch,
                "output_location": {"type": "s3", "prefix": "o/"},
            }
        ]
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        resp = await c.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer t", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == status, resp.text
    if detail:
        assert detail in resp.json()["detail"]
    for task in list(app.state.background_tasks):
        await task
