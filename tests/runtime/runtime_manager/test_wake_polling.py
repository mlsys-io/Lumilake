from types import SimpleNamespace
from typing import Any

import pytest
from flowmesh.models.tasks import TaskStatusPage

from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import api_result, serve
from tests.support.lumid_envs import set_runtime_token
from tests.support.retry import record_sleep
from tests.support.runtime_graphs import single_row_api_request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["PENDING", "PENDING", "DONE"], [0.4, 0.8]),
        (["PENDING", "DISPATCHED", "PENDING", "DONE"], [0.4, 0.2, 0.2]),
    ],
)
async def test_poll_wakes_on_change_and_backs_off_when_idle(
    monkeypatch: pytest.MonkeyPatch, statuses: list[str], expected: list[float]
) -> None:
    set_runtime_token(monkeypatch)
    monkeypatch.setenv("LUMILAKE_POLL_INTERVAL_SECONDS", "5")
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )
    request_info, row_id = single_row_api_request()
    reads: list[str] = []

    async def _submit(_: str) -> Any:
        return SimpleNamespace(tasks=[SimpleNamespace(task_id="t0")], workflow_id="w")

    async def _retrieve(task_id: str) -> Any:
        reads.append(task_id)
        body = {"choices": [{"message": {"content": "ok"}}]}
        item = {
            "index": 0,
            "url": "http://x",
            "status_code": 200,
            "json": body,
            "text": "ok",
            "prompt": "{{prompt}}",
        }
        return api_result(items=[item])

    fake = SimpleNamespace(
        workflows=SimpleNamespace(submit=_submit, cancel=lambda _w: None),
        results=SimpleNamespace(retrieve=_retrieve),
    )
    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda _s: fake))
    pages = [
        TaskStatusPage(
            rows=[{"task_id": "t0", "graph_node_name": row_id}], next_cursor="n"
        )
    ]
    pages += [
        TaskStatusPage(rows=[{"task_id": "t0", "status": s}], next_cursor=s)
        for s in statuses
    ]
    serve(monkeypatch, {}, {"t0": row_id}, pages=pages)
    delays = record_sleep(monkeypatch)
    await FlowmeshRuntimeManager().process_request(
        request_info, Schedule(worker_assignment={"w": [row_id]}), worker_ids=["w"]
    )
    assert delays == expected and reads == ["t0"]
