"""Recorded FlowMesh workflows are cancelled on recovery; missing ones are gone."""

from typing import Any

import pytest
from flowmesh.exceptions import APIError

from lumilake_server.runtime import runtime_manager as manager_module
from lumilake_server.runtime.runtime_manager import cancel_recorded_workflows


class _FakeWorkflows:
    def __init__(self, responses: dict[str, Any]) -> None:
        self._responses = responses
        self.cancelled: list[str] = []

    async def cancel(self, workflow_id: str) -> None:
        self.cancelled.append(workflow_id)
        outcome = self._responses.get(workflow_id)
        if isinstance(outcome, Exception):
            raise outcome


class _FakeFm:
    def __init__(self, workflows: _FakeWorkflows) -> None:
        self.workflows = workflows


def _not_found() -> APIError:
    return APIError(
        "not found",
        status_code=404,
        method="POST",
        url="https://flowmesh.internal/api/v1/workflows/wf-gone/cancel",
    )


@pytest.mark.asyncio
async def test_cancel_recorded_workflows_cancels_each_once_and_ignores_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workflows = _FakeWorkflows({"wf-gone": _not_found()})
    monkeypatch.setattr(
        manager_module,
        "flowmesh_for_server",
        lambda: _FakeFm(workflows),
    )

    cancelled = await cancel_recorded_workflows(["wf-1", "wf-gone", "wf-1"])

    assert cancelled == 1
    assert workflows.cancelled == ["wf-1", "wf-gone"]


@pytest.mark.asyncio
async def test_cancel_recorded_workflows_keeps_going_after_a_server_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed = APIError(
        "boom",
        status_code=500,
        method="POST",
        url="https://flowmesh.internal/api/v1/workflows/wf-1/cancel",
    )
    workflows = _FakeWorkflows({"wf-1": failed})
    monkeypatch.setattr(
        manager_module,
        "flowmesh_for_server",
        lambda: _FakeFm(workflows),
    )

    cancelled = await cancel_recorded_workflows(["wf-1", "wf-2"])

    assert cancelled == 1
    assert workflows.cancelled == ["wf-1", "wf-2"]


@pytest.mark.asyncio
async def test_record_workflow_id_calls_each_member_recorder() -> None:
    manager = manager_module.FlowmeshRuntimeManager()
    seen: list[tuple[str, str]] = []

    async def second(workflow_id: str) -> None:
        seen.append(("req-2", workflow_id))

    async def first(workflow_id: str) -> None:
        seen.append(("req-1", workflow_id))

    manager.set_workflow_recorder("req-1", first)
    manager.set_workflow_recorder("req-2", second)
    await manager._record_workflow_id(["req-1", "req-2", "req-unknown"], "wf-9")
    manager.clear_workflow_recorder("req-1")
    await manager._record_workflow_id(["req-1"], "wf-10")

    assert seen == [("req-1", "wf-9"), ("req-2", "wf-9")]
