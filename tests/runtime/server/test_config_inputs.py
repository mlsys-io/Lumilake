from typing import Any

import pytest
from pydantic import ValidationError

from lumilake_server.runtime.server import LumilakeServerConfig


def test_server_config_rejects_removed_worker_group_size_alias() -> None:
    removed: dict[str, Any] = {"worker_group_size": 1}
    with pytest.raises(ValidationError):
        LumilakeServerConfig(**removed)


def test_server_config_accepts_cpu_and_gpu_group_sizes() -> None:
    config = LumilakeServerConfig(
        is_local=True,
        runtime_url="http://localhost:18080",
        cpu_worker_group_size=1,
        gpu_worker_group_size=2,
    )
    assert config.cpu_worker_group_size == 1
    assert config.gpu_worker_group_size == 2


def test_server_config_requires_one_non_zero_group_size() -> None:
    with pytest.raises(ValueError, match="must be > 0"):
        LumilakeServerConfig(
            is_local=True,
            runtime_url="http://localhost:18080",
            cpu_worker_group_size=0,
            gpu_worker_group_size=0,
        )


def test_server_config_carries_the_worker_image_digest(monkeypatch) -> None:
    for env in ("sha256:" + "0" * 64, ""):
        monkeypatch.setattr("lumilake.envs.LUMILAKE_FLOWMESH_WORKER_IMAGE_DIGEST", env)
        config = LumilakeServerConfig(is_local=True, cpu_worker_group_size=1)
        assert config.flowmesh_worker_image_digest == (env or None)
