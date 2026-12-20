"""Deployment checks for the row Python child's shared IPC mount.

FlowMesh binds every path in ``WORKER_SHARED_RO_MOUNTS`` into every eligible
python task of a worker, so the row Python child's socket directory is visible
to every python task that lands on that worker while it is present. A placement
is admitted only on an idle, dedicated CPU worker whose python tasks get the
one IPC mount with no GPU-only gate hiding it, and whose node runs no other
python-capable worker.

The worker's advertised mount facts come from the pinned FlowMesh SDK 0.1.15
``WorkerCapabilities.shared_ro_mounts`` and ``shared_ro_mounts_gpu_only``.
"""

from collections.abc import Sequence

from flowmesh.models.workers import Worker
from pydantic import BaseModel, ConfigDict

from lumilake_server.runtime.row_python import RowPythonPlacement, RowPythonRefusal

SHARED_RO_MOUNTS_ENV = "WORKER_SHARED_RO_MOUNTS"
SHARED_RO_MOUNTS_GPU_ONLY_ENV = "WORKER_SHARED_RO_MOUNTS_GPU_ONLY"
PYTHON_TASK_TYPE = "python"
DEDICATED_TAG = "dispatch=dedicated"
IDLE_STATUS = "IDLE"
_FALSE_VALUES = frozenset({"false", "0", "no", "off"})


class RowPythonDeploymentRefusal(RowPythonRefusal):
    """The CPU worker or deployment cannot safely host the row Python child."""


class WorkerMountSpec(BaseModel):
    """One shared read-only mount pair, both paths normalized."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    host_path: str
    container_path: str


def _normalize(path: str) -> str:
    return "/" + "/".join(part for part in path.split("/") if part)


def parse_mount_list(raw: str) -> tuple[WorkerMountSpec, ...]:
    """Parse a ``host_path:container_path[,...]`` list the way FlowMesh does."""
    mounts: list[WorkerMountSpec] = []
    for item in raw.split(","):
        entry = item.strip()
        if not entry:
            continue
        host, sep, container = entry.partition(":")
        if not sep or ":" in container:
            raise RowPythonDeploymentRefusal(
                f"{SHARED_RO_MOUNTS_ENV} entry {entry!r} must be"
                " host_path:container_path"
            )
        if not host.startswith("/") or not container.startswith("/"):
            raise RowPythonDeploymentRefusal(
                f"{SHARED_RO_MOUNTS_ENV} entry {entry!r} must use absolute paths"
            )
        mounts.append(
            WorkerMountSpec(
                host_path=_normalize(host), container_path=_normalize(container)
            )
        )
    return tuple(mounts)


def _tag_matches(tag: str, wanted: str) -> bool:
    key, sep, value = wanted.replace(":", "=", 1).partition("=")
    if not sep:
        return tag.strip().lower() == key.strip().lower()
    other_key, other_sep, other_value = tag.strip().replace(":", "=", 1).partition("=")
    if not other_sep:
        return False
    return (
        other_key.strip().lower() == key.strip().lower()
        and other_value.strip().lower() == value.strip().lower()
    )


def _worker_is_dedicated(worker: Worker) -> bool:
    return any(_tag_matches(tag, DEDICATED_TAG) for tag in worker.tags)


def _runs_python(worker: Worker) -> bool:
    return PYTHON_TASK_TYPE in {
        str(task_type) for task_type in worker.capabilities.supported_task_types
    }


def check_worker_mounts(worker: Worker, placement: RowPythonPlacement) -> None:
    """Check ``worker`` advertises the placement's shared IPC mount for CPU tasks."""
    if not _runs_python(worker):
        raise RowPythonDeploymentRefusal(
            f"worker {worker.id} ({worker.alias}) does not run python tasks"
        )
    capabilities = worker.capabilities
    advertised_containers = [
        _normalize(str(path)) for path in capabilities.shared_ro_mounts
    ]
    wanted_container = _normalize(placement.ipc_container_root)
    if wanted_container not in advertised_containers:
        raise RowPythonDeploymentRefusal(
            f"worker {worker.id} ({worker.alias}) has no shared read-only mount"
            f" at {wanted_container}; its mounts are"
            f" {sorted(advertised_containers)}"
        )
    if capabilities.shared_ro_mounts_gpu_only:
        raise RowPythonDeploymentRefusal(
            f"worker {worker.id} ({worker.alias}) sets"
            f" {SHARED_RO_MOUNTS_GPU_ONLY_ENV} on; a CPU python task would not get"
            " the IPC mount"
        )


def check_shared_mount_env(
    raw_mounts: str, raw_gpu_only: str, placement: RowPythonPlacement
) -> None:
    """Check the deployment's shared mount settings name only the IPC mount."""
    mounts = parse_mount_list(raw_mounts)
    wanted = WorkerMountSpec(
        host_path=_normalize(placement.ipc_host_root),
        container_path=_normalize(placement.ipc_container_root),
    )
    if mounts != (wanted,):
        raise RowPythonDeploymentRefusal(
            f"{SHARED_RO_MOUNTS_ENV} must be exactly"
            f" '{placement.ipc_host_root}:{placement.ipc_container_root}', got"
            f" {[mount.model_dump() for mount in mounts]}"
        )
    if raw_gpu_only.strip().lower() not in _FALSE_VALUES:
        raise RowPythonDeploymentRefusal(
            f"{SHARED_RO_MOUNTS_GPU_ONLY_ENV} must be false so CPU python tasks get"
            f" the IPC mount, got {raw_gpu_only!r}"
        )


def check_dedicated_placement(worker: Worker, placement: RowPythonPlacement) -> None:
    """Refuse a placement on a shared, busy or non-idle worker."""
    if placement.worker_id != worker.id:
        raise RowPythonDeploymentRefusal(
            f"placement names worker {placement.worker_id}, checked worker {worker.id}"
        )
    if not _worker_is_dedicated(worker):
        raise RowPythonDeploymentRefusal(
            f"worker {worker.id} ({worker.alias}) is not tagged {DEDICATED_TAG};"
            " the row Python child needs a dedicated worker"
        )
    if str(worker.status) != IDLE_STATUS:
        raise RowPythonDeploymentRefusal(
            f"worker {worker.id} ({worker.alias}) is {worker.status}, not"
            f" {IDLE_STATUS}; a competing submission may hold it"
        )


def check_placement(worker: Worker, placement: RowPythonPlacement) -> None:
    """Admit a dedicated idle worker with the IPC mount for the row Python child."""
    check_dedicated_placement(worker, placement)
    check_worker_mounts(worker, placement)


def _require_worker(workers: Sequence[Worker], placement: RowPythonPlacement) -> Worker:
    target = next(
        (worker for worker in workers if worker.id == placement.worker_id), None
    )
    if target is None:
        raise RowPythonDeploymentRefusal(
            f"placement names worker {placement.worker_id}, which is not registered"
        )
    return target


def _check_no_python_peer(workers: Sequence[Worker], target: Worker) -> None:
    """Refuse when another python-capable worker shares ``target``'s node."""
    for other in workers:
        if other.id == target.id or other.node_id != target.node_id:
            continue
        if _runs_python(other):
            raise RowPythonDeploymentRefusal(
                f"worker {other.id} ({other.alias}) on the same node"
                f" {other.node_id} can run python tasks and would see the row"
                " Python child's socket mount; a dedicated node is required"
            )


def check_worker_settings(
    workers: Sequence[Worker], placement: RowPythonPlacement
) -> None:
    """Check that ``placement`` is the only python-capable worker on its node."""
    _check_no_python_peer(workers, _require_worker(workers, placement))


def check_deployment(workers: Sequence[Worker], placement: RowPythonPlacement) -> None:
    """All checks for one placement: dedicated idle worker, mounts, no python peer."""
    target = _require_worker(workers, placement)
    check_placement(target, placement)
    _check_no_python_peer(workers, target)
