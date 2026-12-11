from typing import Any

import pytest
from pydantic import ValidationError

from lumilake_server.common import ApiConfig, GenerationConfig


def test_generation_config_requires_model_without_api() -> None:
    """A locally-loaded backend has no model to fall back to: GenerationConfig
    rejects a missing/empty ``model`` when ``api`` is not set."""
    with pytest.raises(ValidationError, match="model"):
        GenerationConfig.model_validate({})


def test_generation_config_requires_model_with_api() -> None:
    """API mode is a backend switch, not a model source: it must reject a
    missing ``model`` exactly like local mode, so the workflow spec reads the
    same either way."""
    with pytest.raises(ValidationError, match="model"):
        GenerationConfig.model_validate({"api": ApiConfig()})


def test_generation_config_resolved_model_prefers_api_model_over_top_level() -> None:
    cfg = GenerationConfig(model="top-level-model", api=ApiConfig(model="api-model"))

    assert cfg.resolved_model() == "api-model"


def test_generation_config_resolved_model_falls_back_to_top_level_model() -> None:
    cfg = GenerationConfig(model="top-level-model", api=ApiConfig())

    assert cfg.resolved_model() == "top-level-model"


def test_generation_config_resolved_model_returns_local_model_without_api() -> None:
    cfg = GenerationConfig(model="local-model")

    assert cfg.resolved_model() == "local-model"


def test_generation_config_rejects_non_dict_api() -> None:
    """A YAML ``api: "x"`` must fail validation where the config is
    constructed, not crash later as an AttributeError when the runtime graph
    calls ``api_config.url``. GenerationConfig rejects any non-dict,
    non-``ApiConfig``, non-``None`` value for ``api``."""
    non_mapping: dict[str, Any] = {"model": "local-model", "api": "x"}
    with pytest.raises(ValidationError, match="api"):
        GenerationConfig.model_validate(non_mapping)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"output_enforcement": {"text_regex": "x", "json_schema": {}}},
        {"output_enforcement": {"mode": "x", "text_regex": "x"}},
        {"output_enforcement": {"max_attempts": 0, "text_regex": "x"}},
        {"num_beams": 0},
    ],
)
def test_generation_config_rejects_invalid_options(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        GenerationConfig(model="m", **kwargs)
