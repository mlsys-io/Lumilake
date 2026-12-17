"""The completion poll wakes promptly after a status change and backs off when idle."""

from types import SimpleNamespace
from typing import Any

import pytest
from flowmesh.models.tasks import TaskStatusPage

from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import API_URL, api_result, serve
from tests.support.lumid_envs import set_runtime_token
from tests.support.retry import record_sleep
from tests.support.runtime_graphs import single_row_api_request


def _page(status: str) -> TaskStatusPage:
    return TaskStatusPage(
        rows=[{"task_id": "task-row0", "status": status}],
        next_cursor=f"c-{status}",
    )


async def _run_polls(
    monkeypatch: pytest.MonkeyPatch, statuses: list[str]
) -> tuple[list[float], str]:
    set_runtime_token(monkeypatch)
    monkeypatch.setenv("LUMILAKE_POLL_INTERVAL_SECONDS", "5")
    manager = FlowmeshRuntimeManager()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )
    request_info, row_id = single_row_api_request()

    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id="task-row0")], workflow_id="wf-1"
            )

        async def cancel(self, workflow_id: str) -> None:
            pass

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            return api_result(
                items=[
                    {
                        "index": 0,
                        "url": API_URL,
                        "status_code": 200,
                        "json": {
                            "choices": [{"message": {"content": "assistant reply"}}]
                        },
                        "text": "assistant reply",
                        "prompt": "{{prompt}}",
                    }
                ]
            )

    class _FakeFm:
        def __init__(self) -> None:
            self.workflows = _FakeWorkflows()
            self.results = _FakeResults()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _FakeFm()))
    node_page = TaskStatusPage(
        rows=[{"task_id": "task-row0", "graph_node_name": row_id}],
        next_cursor="node",
    )
    pages = [node_page, *(_page(status) for status in statuses)]
    serve(monkeypatch, {}, {"task-row0": row_id}, pages=pages)
    delays = record_sleep(monkeypatch)

    await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )
    return delays, row_id


@pytest.mark.asyncio
async def test_poll_backs_off_when_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    delays, _ = await _run_polls(monkeypatch, ["PENDING", "PENDING", "DONE"])
    assert delays == [0.4, 0.8]


@pytest.mark.asyncio
async def test_a_changed_poll_resets_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    delays, _ = await _run_polls(
        monkeypatch, ["PENDING", "DISPATCHED", "PENDING", "DONE"]
    )
    assert delays == [0.4, 0.2, 0.2]
