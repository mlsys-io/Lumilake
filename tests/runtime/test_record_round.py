"""A standalone request names the round its records are stored at."""

from typing import Any

import pytest
from pydantic import ValidationError

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.utils.job_storage import InMemoryJobStorage

# The submit route builds the job storage when it is imported; this test never
# writes an archive, so it swaps the in-memory one in first, as the server tests do.
job_storage_module._job_storage = InMemoryJobStorage()

from lumilake_server.routes.jobs import JobSubmitItem  # noqa: E402
from lumilake_server.runtime.protocol import LumilakeRequestConfig  # noqa: E402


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


def _submit_item(**overrides: object) -> Any:
    values: dict[str, object] = {
        "workflow": "{}",
        "inputs": {"Rows": ["a"]},
        "output_location": {"type": "s3", "prefix": "p/"},
    }
    values.update(overrides)
    return JobSubmitItem.model_validate(values)


def test_a_submission_entry_defaults_to_round_zero() -> None:
    assert _submit_item().round == 0


def test_a_submission_entry_carries_its_round() -> None:
    assert _submit_item(round=4).round == 4


def test_a_negative_submission_round_is_refused() -> None:
    with pytest.raises(ValidationError):
        _submit_item(round=-2)


_SEEDED_WORKFLOW: dict[str, Any] = {
    "seed": 7,
    "name": "seeded",
    "inputs": {},
    "ops": [
        {
            "id": "Rows",
            "op": "DataOp",
            "inputs": [],
            "data": ['{"case_id": "c1"}'],
        },
        {
            "id": "Answer",
            "op": "LLMChatOp",
            "inputs": ["Rows"],
            "config": {"model": "m"},
            "messages": [{"role": "user", "content": "hi"}],
            "rowwise_template": "{v}",
            "rowwise_columns": [{"label": "v", "node": "Rows"}],
            "rowwise_seed": {"key": {"node": "Rows", "path": "items.output.case_id"}},
        },
    ],
    "outputs": [{"name": "out", "ref": "Answer"}],
}


def _seed_round(round_number: int) -> int:
    """The round a parsed workflow's generated seed step draws at."""
    import re

    import yaml

    from lumilake_server.parser import keyed_seed, parse_yaml_payload

    parsed = parse_yaml_payload(
        yaml.safe_dump(_SEEDED_WORKFLOW), round_number=round_number
    )
    graph = next(iter(parsed.values()))["graph"]
    step = next(
        op for op in graph.values() if op.get("fn_name") == keyed_seed.SEED_FN_NAME
    )
    match = re.search(r"^_ROUND: Any = (\d+)$", step["_code"], re.MULTILINE)
    assert match is not None, "the seed step declares no literal round"
    return int(match.group(1))


def test_a_static_yaml_seed_draws_at_the_round_it_is_parsed_with() -> None:
    """The static parse seeds a keyed row at the round it is given, so one
    round's records differ from another's and the same round repeats them."""
    assert _seed_round(1) == _seed_round(1)
    assert _seed_round(1) != _seed_round(2)
