"""CLI coverage for ``lumilake trace fetch``."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from lumilake_cli.commands import trace as trace_cmd
from lumilake_cli.commands.trace import app
from lumilake_cli.core.http import HttpError

_ROWS = [
    {"name": "job", "attributes": {"job_id": "req-1"}},
    {"name": "task", "attributes": {"flowmesh.type": "compute"}},
]


class _StubResponse:
    text = "".join(json.dumps(row) + "\n" for row in _ROWS)


class _StubClient:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, Any]] = []
        self._fail = fail

    def get(self, path: str, **kwargs: Any) -> _StubResponse:
        self.calls.append((path, kwargs.get("version_prefix")))
        if self._fail:
            raise HttpError("404 job not found")
        return _StubResponse()

    def download(self, path: str, output_path: Path, **kwargs: Any) -> None:
        self.calls.append((path, kwargs.get("version_prefix")))
        if self._fail:
            raise HttpError("404 job not found")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(_StubResponse.text, encoding="utf-8")


def test_trace_fetch_prints_rows(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _StubClient()
    monkeypatch.setattr(trace_cmd, "client_from_config", lambda: client)
    result = runner.invoke(app, ["fetch", "req-1"])
    assert result.exit_code == 0, result.stdout
    assert client.calls == [("/trace/jobs/req-1/spans", True)]
    assert '"name": "job"' in result.stdout
    assert '"name": "task"' in result.stdout


def test_trace_fetch_writes_output_file(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _StubClient()
    monkeypatch.setattr(trace_cmd, "client_from_config", lambda: client)
    output = tmp_path / "spans.jsonl"
    result = runner.invoke(app, ["fetch", "req-1", "-o", str(output)])
    assert result.exit_code == 0, result.stdout
    assert client.calls == [("/trace/jobs/req-1/spans", True)]
    lines = output.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["name"] for line in lines] == ["job", "task"]


def test_trace_fetch_reports_error(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _StubClient(fail=True)
    monkeypatch.setattr(trace_cmd, "client_from_config", lambda: client)
    result = runner.invoke(app, ["fetch", "req-gone"])
    assert result.exit_code == 1
    assert "job not found" in result.output
