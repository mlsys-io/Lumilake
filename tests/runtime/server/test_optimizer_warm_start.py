"""The server warms the optimizer process at start for a local default optimizer."""

import asyncio
import logging
import time
from collections.abc import Generator
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

import pytest

from lumilake import envs
from lumilake_server.runtime import server as server_module
from lumilake_server.runtime.optimizer import OPTIMIZER_PROVIDERS
from lumilake_server.runtime.optimizer import process as process_module
from lumilake_server.runtime.optimizer.process import OptimizerProcessUnavailable
from lumilake_server.runtime.optimizer.remote import RemoteOptimizer
from tests.runtime.server.conftest import schedule
from tests.support import optimizer_bulk_schedule_plugin
from tests.support.runtime_server import RecordingRuntimeManager

_WARM_PLUGIN = "tests.support.optimizer_bulk_schedule_plugin"


@pytest.fixture()
def warm_plugin(
    monkeypatch: pytest.MonkeyPatch, clean_providers: None
) -> Generator[None, None, None]:
    monkeypatch.setenv("LUMILAKE_PLUGINS", _WARM_PLUGIN)
    monkeypatch.setattr(envs, "LUMILAKE_PLUGINS", [_WARM_PLUGIN])
    OPTIMIZER_PROVIDERS.extend(
        optimizer_bulk_schedule_plugin.install().optimizer_providers
    )
    yield None


@pytest.mark.asyncio
async def test_server_start_warms_the_optimizer_process_before_any_call(
    server_factory, warm_plugin: None
) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()
    try:
        server.start()
        warm = process_module.get_optimizer_process()
        for _ in range(500):
            if warm.started:
                break
            await asyncio.sleep(0.01)
        assert warm.started
        warm_pid = warm.pid
        result = await schedule(server, "warm-pid", request_id="req-1")
    finally:
        server.close()
    assert warm_pid is not None
    assert result.worker_assignment["w1"][0] == f"pid-{warm_pid}"
    assert not warm.started


@pytest.mark.asyncio
async def test_remote_default_optimizer_does_not_warm_the_process(
    server_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = RemoteOptimizer(
        base_url="http://127.0.0.1:9", optimizer_type="halo-greedy"
    )
    monkeypatch.setattr(server_module, "create_optimizer", lambda **kwargs: remote)
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()
    try:
        server.start()
        await asyncio.sleep(0.3)
        assert not process_module.get_optimizer_process().started
    finally:
        server.close()


@pytest.mark.asyncio
async def test_failed_warm_start_is_logged_and_the_first_call_starts_it(
    server_factory,
    warm_plugin: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    attempts: list[int] = []
    original = process_module.OptimizerProcess._ensure_started

    def flaky(self: process_module.OptimizerProcess) -> tuple[BaseProcess, Connection]:
        attempts.append(1)
        if len(attempts) == 1:
            raise OptimizerProcessUnavailable("spawn failed")
        return original(self)

    monkeypatch.setattr(process_module.OptimizerProcess, "_ensure_started", flaky)
    server = server_factory()
    server.logger = logging.getLogger("test.warm_start")
    server.runtime_manager = RecordingRuntimeManager()
    try:
        with caplog.at_level(logging.WARNING, logger="test.warm_start"):
            server.start()
            for _ in range(500):
                if attempts:
                    break
                await asyncio.sleep(0.01)
            assert attempts == [1]
            await asyncio.sleep(0.1)
            result = await schedule(server, "warm-pid", request_id="req-1")
        warned = [
            record.getMessage()
            for record in caplog.records
            if "Warm optimizer process failed to start" in record.getMessage()
        ]
        assert warned
        assert "spawn failed" in warned[0]
        assert result.worker_assignment["w1"][0].startswith("pid-")
        assert len(attempts) == 2
    finally:
        server.close()


@pytest.mark.asyncio
async def test_hung_warm_start_times_out_and_the_first_call_starts_it(
    server_factory,
    warm_plugin: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    attempts: list[int] = []
    original = process_module.OptimizerProcess._ensure_started

    def hang_once(
        self: process_module.OptimizerProcess,
    ) -> tuple[BaseProcess, Connection]:
        attempts.append(1)
        if len(attempts) == 1:
            time.sleep(1.0)
            raise OptimizerProcessUnavailable("spawn hung")
        return original(self)

    monkeypatch.setattr(process_module.OptimizerProcess, "_ensure_started", hang_once)
    monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 0.2)
    server = server_factory()
    server.logger = logging.getLogger("test.warm_start_timeout")
    server.runtime_manager = RecordingRuntimeManager()
    try:
        with caplog.at_level(logging.WARNING, logger="test.warm_start_timeout"):
            server.start()
            for _ in range(500):
                if attempts:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.3)
            warned = [
                record.getMessage()
                for record in caplog.records
                if "Warm optimizer process failed to start" in record.getMessage()
            ]
            assert warned
            assert "timed out" in warned[0]
            monkeypatch.setattr(
                envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 60
            )
            await asyncio.sleep(1.0)
            result = await schedule(server, "warm-pid", request_id="req-1")
        assert result.worker_assignment["w1"][0].startswith("pid-")
        assert len(attempts) == 2
    finally:
        server.close()
