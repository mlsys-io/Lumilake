"""A standalone request names the round its records are stored at."""

import pytest
from pydantic import ValidationError

from lumilake_server.runtime.protocol import LumilakeRequestConfig


def _config(**overrides: int | str) -> LumilakeRequestConfig:
    values: dict[str, object] = {"user_id": "u", "principal_id": "p", **overrides}
    return LumilakeRequestConfig.model_validate(values)


def test_a_standalone_job_stores_at_the_named_round() -> None:
    assert _config(record_round=7).semantic_round == 7


def test_a_standalone_job_defaults_to_round_zero() -> None:
    assert _config().semantic_round == 0


def test_a_chain_round_wins_over_the_named_record_round() -> None:
    """A dynamic child keeps its one-based chain round; ``record_round`` is
    read only when the request belongs to no chain."""
    config = _config(chain_id="parent", chain_round=2, record_round=9)
    assert config.semantic_round == 3


def test_a_negative_record_round_is_refused() -> None:
    with pytest.raises(ValidationError):
        _config(record_round=-1)
