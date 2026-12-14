"""Stage latency: the status poll follows a completion instead of waiting out a
fixed interval, and a slow response archive does not hold up the request's
completion path.
"""

import asyncio
from typing import Any

import pytest

from lumilake import envs
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import serve
from tests.support.lumid_envs import set_runtime_token
from tests.support.runtime_graphs import single_row_api_request

_POLL_INTERVAL = 30.0


def _fm_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from tests.runtime.runtime_manager.conftest import api_result

    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id="task-row0")], workflow_id="wf-1"
            )

        async def cancel(self, workflow_id: str) -> None:
            return None

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            return api_result(
                items=[
                    {
                        "index": 0,
                        "url": "https://api.example.com/v1/chat",
                        "status_code": 200,
                        "json": {"choices": [{"message": {"content": "reply"}}]},
                        "text": "reply",
                    }
                ]
            )

    class _FakeFm:
        def __init__(self) -> None:
            self.workflows = _FakeWorkflows()
            self.results = _FakeResults()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _FakeFm()))


@pytest.mark.asyncio
async def test_poll_shortens_its_wait_after_a_stage_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fixed 5 s poll makes a short stage wait for the next tick. A poll that
    saw a task finish must be followed by a short one, so a stage completing
    just after its predecessor is noticed at once."""
    set_runtime_token(monkeypatch)
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", _POLL_INTERVAL)
    manager = FlowmeshRuntimeManager()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )
    request_info, row_id = single_row_api_request()
    _fm_patch(monkeypatch)

    statuses = {"task-row0": "PENDING"}
    polls = {"count": 0}

    async def _list(
        self: FlowmeshRuntimeManager,
        workflow_id: str,
        fields: list[str] | None = None,
        cursor: str | None = None,
    ) -> Any:
        from flowmesh.models.tasks import TaskStatusPage

        if fields is None:
            polls["count"] += 1
            if polls["count"] >= 2:
                statuses["task-row0"] = "DONE"
        return TaskStatusPage(
            rows=[
                {
                    "task_id": "task-row0",
                    "status": statuses["task-row0"],
                    "graph_node_name": row_id,
                }
            ],
            next_cursor="task-row0",
        )

    monkeypatch.setattr(FlowmeshRuntimeManager, "fetch_workflow_task_statuses", _list)

    loop = asyncio.get_running_loop()
    started = loop.time()
    await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )
    assert loop.time() - started < _POLL_INTERVAL / 2


@pytest.mark.asyncio
async def test_slow_archive_does_not_hold_up_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A response artifact upload that takes far longer than the request must
    not delay the request's return; the file is written in the background."""
    set_runtime_token(monkeypatch)
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", 0.05)
    manager = FlowmeshRuntimeManager()
    storage = InMemoryJobStorage()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: storage,
    )
    request_info, row_id = single_row_api_request()
    _fm_patch(monkeypatch)
    serve(monkeypatch, {"task-row0": "DONE"}, {"task-row0": row_id})

    original = manager._save_task_response
    saved = asyncio.Event()

    async def _slow(*args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(0.5)
        await original(*args, **kwargs)
        saved.set()

    monkeypatch.setattr(manager, "_save_task_response", _slow)

    loop = asyncio.get_running_loop()
    started = loop.time()
    result = await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )
    # The response is aggregated without waiting out the 0.5 s upload.
    assert result["flat_outputs"][row_id] == ["reply"]
    assert loop.time() - started < 0.4
    # The archive still lands before the server tears down.
    await asyncio.wait_for(manager.drain_archive_tasks(), timeout=2.0)
    assert saved.is_set()
