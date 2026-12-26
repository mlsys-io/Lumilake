"""A batch's submission archive is uploaded while FlowMesh takes the workflow."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from flowmesh.exceptions import APIError

from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import API_URL, api_result, serve
from tests.support.lumid_envs import set_runtime_token
from tests.support.runtime_graphs import single_row_api_request

JOB_SPEC = "/flowmesh_job.yaml"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upload_fails,during,raised",
    [
        (False, None, None),
        (True, None, RuntimeError),
        (True, "request cancel", RequestCancelledError),
        (True, "submit error", APIError),
        (True, "task cancel", asyncio.CancelledError),
    ],
    ids=["ok", "upload-fails", "cancelled", "rejected", "task-cancelled"],
)
async def test_workflow_is_submitted_while_the_job_spec_uploads(
    monkeypatch: pytest.MonkeyPatch,
    flowmesh_manager: FlowmeshRuntimeManager,
    job_storage: InMemoryJobStorage,
    upload_fails: bool,
    during: str | None,
    raised: type[BaseException] | None,
) -> None:
    submitted, uploading, release = (threading.Event() for _ in range(3))
    submitted_during_upload: list[bool] = []
    uploaded: list[str] = []
    save = job_storage.save_artifact
    if during != "task cancel":
        release.set()

    def slow_save(job_id: str, name: str, data: bytes, content_type: str) -> str:
        if not name.endswith(JOB_SPEC):
            return save(job_id, name, data, content_type)
        submitted_during_upload.append(submitted.wait(timeout=5))
        uploading.set()
        release.wait(timeout=5)
        uploaded.append(name)
        if upload_fails:
            raise RuntimeError("archive unavailable")
        return save(job_id, name, data, content_type)

    async def submit(task_yaml: str) -> SimpleNamespace:
        submitted.set()
        if during == "request cancel":
            await flowmesh_manager.cancel_request(request_info.request_id)
        if during == "submit error":
            raise APIError("rejected", status_code=422, method="POST", url="/")
        return SimpleNamespace(
            tasks=[SimpleNamespace(task_id="t1")], workflow_id="wf-1"
        )

    cancel = AsyncMock()
    reply = {"choices": [{"message": {"content": "reply"}}]}
    row = {"index": 0, "url": API_URL, "status_code": 200, "json": reply}
    set_runtime_token(monkeypatch)
    request_info, row_id = single_row_api_request()
    flowmesh = SimpleNamespace(
        workflows=SimpleNamespace(submit=submit, cancel=cancel),
        results=SimpleNamespace(
            retrieve=AsyncMock(return_value=api_result(items=[row]))
        ),
    )
    monkeypatch.setattr(job_storage, "save_artifact", slow_save)
    monkeypatch.setattr(
        FlowmeshRuntimeManager, "fm", property(lambda manager: flowmesh)
    )
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.flowmesh_for_server", lambda: flowmesh
    )
    serve(monkeypatch, {"t1": "DONE"}, {"t1": row_id})
    run = asyncio.create_task(
        flowmesh_manager.process_request(
            request_info,
            Schedule(worker_assignment={"worker-1": [row_id]}),
            ["worker-1"],
        )
    )
    if during == "task cancel":
        assert await asyncio.to_thread(uploading.wait, 5)
        run.cancel()
        await asyncio.wait([run], timeout=0.2)
        assert not run.done()
        release.set()

    if raised is None:
        await run
        cancel.assert_not_awaited()
    else:
        with pytest.raises(raised):
            await run
        if during in (None, "request cancel"):
            cancel.assert_awaited_with("wf-1")
        elif during == "task cancel":
            cancel.assert_not_awaited()
    assert submitted_during_upload == [True]
    assert len(uploaded) == 1
