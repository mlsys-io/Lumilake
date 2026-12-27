import importlib
import sys
import types

import dotenv
import pytest

import lumilake


def _reload_envs(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A fresh ``lumilake.envs`` that reads only the patched environment."""
    monkeypatch.setattr(dotenv, "find_dotenv", lambda: "")
    monkeypatch.setattr(lumilake, "envs", sys.modules["lumilake.envs"])
    monkeypatch.delitem(sys.modules, "lumilake.envs")
    return importlib.import_module("lumilake.envs")


@pytest.mark.parametrize(
    "name",
    ["LUMILAKE_RECOVER_IN_FLIGHT_JOBS", "LUMILAKE_CAPACITY_AWARE_SELECTION"],
)
@pytest.mark.parametrize(("value", "on"), [("", True), ("  ", True), ("0", False)])
def test_default_on_switch_takes_an_empty_value_as_its_default(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, on: bool
) -> None:
    monkeypatch.setenv(name, value)
    assert getattr(_reload_envs(monkeypatch), name) is on
