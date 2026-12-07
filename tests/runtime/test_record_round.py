"""A submission may name the round its static records are stored at."""

import re
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from lumilake_server.parser import keyed_seed, parse_yaml_payload
from lumilake_server.runtime.protocol import LumilakeRequestConfig


@pytest.fixture
def request_model() -> Any:
    """The submission request model, imported after the job storage is in memory.

    Importing the submit route builds the job storage, which needs an archive
    prefix; the test never writes one, so it swaps the in-memory storage in
    first, as the server tests do.
    """
    import lumilake_server.utils.job_storage as job_storage_module
    from lumilake_server.utils.job_storage import InMemoryJobStorage

    job_storage_module._job_storage = InMemoryJobStorage()
    from lumilake_server.routes.jobs import JobSubmitItem, JobWorkflowRequest

    return JobWorkflowRequest[JobSubmitItem]


def _config(**overrides: int | str) -> LumilakeRequestConfig:
    values: dict[str, object] = {"user_id": "u", "principal_id": "p", **overrides}
    return LumilakeRequestConfig.model_validate(values)


def test_a_job_that_names_no_round_stores_at_zero_and_seeds_as_before() -> None:
    """No ``record_round`` reproduces the base behaviour exactly: the record
    address is 0 and the keyed seed step is the one a parse without a round
    emits, so an unchanged static job draws as it always has."""
    assert _config().semantic_round == 0
    assert _config().record_round is None
    assert _drawn_round(_parse()) is None


def test_a_named_round_stores_and_seeds_at_round_plus_one() -> None:
    """A standalone round ``r`` mirrors a dynamic run's round ``r`` in both: the
    records are stored at ``r + 1`` and the keyed rows draw at ``r + 1``, the
    round index that dynamic round parses at."""
    assert _config(record_round=3).semantic_round == 4
    assert _drawn_round(_parse(round_number=3 + 1)) == 4
    assert _drawn_round(_parse(round_number=3 + 1)) != _drawn_round(_parse())


def test_a_chain_round_ignores_a_named_record_round() -> None:
    config = _config(chain_id="parent", chain_round=2, record_round=9)
    assert config.semantic_round == 3


def test_a_negative_named_round_is_refused() -> None:
    with pytest.raises(ValidationError):
        _config(record_round=-1)


def test_the_submission_carries_one_round_for_the_job(request_model: Any) -> None:
    def body(**extra: object) -> dict[str, Any]:
        return {
            "data": [
                {
                    "workflow": "{}",
                    "inputs": {"Rows": ["a"]},
                    "output_location": {"type": "s3", "prefix": "p/"},
                }
            ],
            **extra,
        }

    assert request_model.model_validate(body()).round is None
    assert request_model.model_validate(body(round=2)).round == 2


def test_the_submission_refuses_a_negative_round(request_model: Any) -> None:
    with pytest.raises(ValidationError):
        request_model.model_validate({"data": [], "round": -1})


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


def _parse(round_number: int | None = None) -> dict[str, Any]:
    return parse_yaml_payload(
        yaml.safe_dump(_SEEDED_WORKFLOW), round_number=round_number
    )


def _drawn_round(parsed: dict[str, Any]) -> int | None:
    """The round the generated keyed-seed step draws at, or ``None`` when it
    draws with no round, as a job that names none does."""
    graph = next(iter(parsed.values()))["graph"]
    step = next(
        op for op in graph.values() if op.get("fn_name") == keyed_seed.SEED_FN_NAME
    )
    match = re.search(r"^_ROUND(?:: Any)? = (\w+)$", step["_code"], re.MULTILINE)
    assert match is not None, "the seed step declares no round"
    literal = match.group(1)
    return None if literal == "None" else int(literal)
