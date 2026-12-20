"""Row Python deployment checks: dedicated worker, exact IPC mount, no peers."""

from typing import Any

import pytest
from flowmesh.models.workers import Worker, WorkerCapabilities

from lumilake_server.runtime.row_python import RowPythonPlacement
from lumilake_server.runtime.row_python_deploy import (
    RowPythonDeploymentRefusal,
    check_deployment,
    check_placement,
    check_shared_mount_env,
    check_worker_settings,
    parse_mount_list,
)


def _worker(
    worker_id: str = "wkr-row",
    *,
    node_id: str = "node-a",
    python: bool = True,
    mounts: list[str] | None = None,
    gpu_only: bool = False,
    tags: list[str] | None = None,
    status: str = "IDLE",
) -> Worker:
    task_types = ["python", "inference"] if python else ["inference"]
    return Worker(
        id=worker_id,
        alias=worker_id,
        namespace="ns",
        cluster="c",
        node_id=node_id,
        node_alias=node_id,
        status=status,
        capabilities=WorkerCapabilities(
            supported_task_types=frozenset(task_types),
            shared_ro_mounts=["/mnt/ll-row"] if mounts is None else mounts,
            shared_ro_mounts_gpu_only=gpu_only,
        ),
        tags=[] if tags is None else tags,
    )


def _placement(worker_id: str = "wkr-row") -> RowPythonPlacement:
    return RowPythonPlacement(
        worker_id=worker_id,
        ipc_host_root="/run/ll-row/current",
        ipc_container_root="/mnt/ll-row",
    )


def _env() -> dict[str, Any]:
    return {
        "WORKER_SHARED_RO_MOUNTS": "/run/ll-row/current:/mnt/ll-row",
        "WORKER_SHARED_RO_MOUNTS_GPU_ONLY": "false",
    }


def test_a_dedicated_worker_with_the_exact_ipc_mount_is_admitted() -> None:
    worker = _worker(tags=["dispatch=dedicated", "pool=row"])
    check_placement(worker, _placement(), _env())
    check_worker_settings([worker], _placement())


def test_a_shared_worker_is_refused() -> None:
    with pytest.raises(RowPythonDeploymentRefusal, match="not tagged"):
        check_placement(_worker(), _placement(), _env())


def test_an_occupied_dedicated_worker_is_refused() -> None:
    with pytest.raises(RowPythonDeploymentRefusal, match="competing submission"):
        check_placement(
            _worker(tags=["dispatch=dedicated"], status="BUSY"), _placement(), _env()
        )


def test_a_worker_without_the_ipc_mount_is_refused() -> None:
    with pytest.raises(RowPythonDeploymentRefusal, match="no shared read-only mount"):
        check_placement(
            _worker(tags=["dispatch=dedicated"], mounts=["/models/hf"]),
            _placement(),
            _env(),
        )


def test_a_gpu_only_worker_is_refused() -> None:
    with pytest.raises(RowPythonDeploymentRefusal, match="GPU_ONLY"):
        check_placement(
            _worker(tags=["dispatch=dedicated"], gpu_only=True), _placement(), _env()
        )


def test_a_worker_that_cannot_run_python_is_refused() -> None:
    with pytest.raises(RowPythonDeploymentRefusal, match="does not run python"):
        check_placement(
            _worker(tags=["dispatch=dedicated"], python=False), _placement(), _env()
        )


def test_mount_env_must_name_only_the_ipc_mount_and_be_cpu_visible() -> None:
    check_shared_mount_env("/run/ll-row/current:/mnt/ll-row", "false", _placement())
    with pytest.raises(RowPythonDeploymentRefusal, match="must be exactly"):
        check_shared_mount_env(
            "/run/ll-row/current:/mnt/ll-row,/srv/hf:/models/hf", "false", _placement()
        )
    with pytest.raises(RowPythonDeploymentRefusal, match="GPU_ONLY"):
        check_shared_mount_env("/run/ll-row/current:/mnt/ll-row", "true", _placement())


def test_worker_env_missing_the_mount_report_is_refused() -> None:
    with pytest.raises(RowPythonDeploymentRefusal, match="does not report"):
        check_placement(
            _worker(tags=["dispatch=dedicated"]), _placement(), worker_env={}
        )


def test_a_second_python_worker_on_the_same_node_is_refused() -> None:
    first = _worker(tags=["dispatch=dedicated"])
    peer = _worker("wkr-other", node_id="node-a")
    with pytest.raises(RowPythonDeploymentRefusal, match="same node"):
        check_worker_settings([first, peer], _placement())


def test_workers_on_other_nodes_or_without_python_are_allowed() -> None:
    first = _worker(tags=["dispatch=dedicated"])
    other_node = _worker("wkr-other-node", node_id="node-b")
    gpu_only_peer = _worker("wkr-gpu", node_id="node-a", python=False)
    check_worker_settings([first, other_node, gpu_only_peer], _placement())
    with pytest.raises(RowPythonDeploymentRefusal, match="not registered"):
        check_worker_settings([other_node], _placement())


def test_mount_list_parsing_requires_absolute_host_container_pairs() -> None:
    assert parse_mount_list("/run/ll-row/current:/mnt/ll-row") == (
        ("/run/ll-row/current", "/mnt/ll-row"),
    )
    assert parse_mount_list(" /a/:/b/ , ") == (("/a", "/b"),)
    with pytest.raises(RowPythonDeploymentRefusal, match="host_path:container_path"):
        parse_mount_list("/run/ll-row/current")
    with pytest.raises(RowPythonDeploymentRefusal, match="absolute paths"):
        parse_mount_list("run/ll-row/current:/mnt/ll-row")


def test_full_deployment_check_admits_a_single_dedicated_cpu_worker() -> None:
    worker = _worker(tags=["dispatch=dedicated"])
    check_deployment([worker], _placement(), _env())
    with pytest.raises(RowPythonDeploymentRefusal, match="not registered"):
        check_deployment([], _placement(), _env())
