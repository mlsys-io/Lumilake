"""Keyed RepeatOp submissions must run as one unsliced invocation."""

import logging
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.middleware import TraceIdMiddleware
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.server.test_gpu_guard_fail_fast import _FakeRuntimeServer

pytestmark = [
    pytest.mark.usefixtures("reset_hooks"),
    pytest.mark.usefixtures("anyio_backend"),
]


def _row_workflow() -> dict[str, Any]:
    return {
        "name": "rows",
        "inputs": {"Touched": ["a", "b"], "TopicStrings": ["t"]},
        "functions": {"row": "def row(inputs):\n    return inputs"},
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 4,
                "attempt_seconds": [40, 80],
                "output": "Step",
                "body": [
                    {
                        "id": "Step",
                        "op": "LambdaOp",
                        "inputs": ["$in", "TopicStrings"],
                        "mode": "list",
                        "fn_name": "row",
                        "uses": ["row"],
                    }
                ],
            },
            {
                "id": "Endpoints",
                "op": "LambdaOp",
                "inputs": ["Updated"],
                "mode": "list",
                "fn_name": "row",
                "uses": ["row"],
            },
        ],
        "outputs": [{"name": "result", "ref": "Endpoints"}],
    }


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    storage = InMemoryJobStorage()
    job_storage_module._job_storage = storage
    job_routes_module.jobs.clear()
    job_routes_module._job_storage = storage
    fake_server = _FakeRuntimeServer()
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: fake_server),
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_instance",
        classmethod(lambda cls: fake_server),
    )
    monkeypatch.setattr(
        job_routes_module, "build_request_data_profile_tasks", lambda **_: []
    )
    application = FastAPI()
    application.state.logger = logging.getLogger("test.row_slice_refusal")
    application.state.background_tasks = set()
    application.add_middleware(TraceIdMiddleware)
    application.include_router(job_routes_module.router)
    return application


@pytest.mark.anyio
async def test_submit_refuses_a_sliced_keyed_repeat(app: FastAPI) -> None:
    import json

    body = {
        "data": [
            {
                "name": "rows",
                "workflow": json.dumps(_row_workflow()),
                "inputs": {"Touched": ["a", "b"], "TopicStrings": ["t"]},
                "output_location": {"type": "s3", "prefix": "out/"},
            }
        ]
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={
                "Authorization": "Bearer token",
                "Workflow-Format": "yaml",
            },
        )
    assert resp.status_code == 422
    assert "keyed RepeatOp" in resp.json()["detail"]
    assert job_routes_module.jobs == {}


@pytest.mark.anyio
async def test_submit_accepts_one_unsliced_keyed_repeat(app: FastAPI) -> None:
    import json

    body = {
        "data": [
            {
                "name": "rows",
                "workflow": json.dumps(_row_workflow()),
                "inputs": {
                    "Touched": ["a", "b"],
                    "TopicStrings": ["t"],
                },
                "input_batch_size": 2,
                "output_location": {"type": "s3", "prefix": "out/"},
            }
        ]
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={
                "Authorization": "Bearer token",
                "Workflow-Format": "yaml",
            },
        )
    assert resp.status_code == 200, resp.text
    assert len(job_routes_module.jobs) == 1


@pytest.mark.anyio
async def test_preview_refuses_a_sliced_keyed_repeat(app: FastAPI) -> None:
    import json

    body = {
        "data": [
            {
                "name": "rows",
                "workflow": json.dumps(_row_workflow()),
                "inputs": {"Touched": ["a", "b"], "TopicStrings": ["t"]},
            }
        ]
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs/preview",
            json=body,
            headers={
                "Authorization": "Bearer token",
                "Workflow-Format": "yaml",
            },
        )
    assert resp.status_code == 422
    assert "keyed RepeatOp" in resp.json()["detail"]
