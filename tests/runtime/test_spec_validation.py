"""The one message a failed op-entry validation reports."""

import pytest
from pydantic import BaseModel, TypeAdapter

from lumilake_server.data_specs import KeySeed, NodeRead
from lumilake_server.ops.spec_validation import validate_fields, validate_union

_SEED_FORM: TypeAdapter[KeySeed | NodeRead] = TypeAdapter(KeySeed | NodeRead)


class _TwoFields(BaseModel):
    first: int
    second: int


def test_a_union_refusal_names_the_user_field_not_the_branch() -> None:
    """A key form with a bad pairing names ``pairing``, never the branch class."""
    with pytest.raises(ValueError) as raised:
        validate_union(
            _SEED_FORM,
            {"key": {"node": "Cases", "path": "items.output"}, "pairing": "nope"},
            "LLMChatOp 'A' rowwise_seed",
        )
    message = str(raised.value)
    assert message.startswith("LLMChatOp 'A' rowwise_seed: ")
    assert "pairing:" in message
    assert "KeySeed" not in message and "NodeRead" not in message


def test_a_plain_model_refusal_reports_every_field() -> None:
    """``validate_fields`` reports each failing field with its own path."""
    with pytest.raises(ValueError) as raised:
        validate_fields(_TwoFields, {"first": "x", "second": "y"}, "op")
    message = str(raised.value)
    assert message.startswith("op: ")
    assert "first:" in message and "second:" in message


def test_a_union_refusal_of_a_non_mapping_names_no_branch() -> None:
    """A seed that is not a mapping is refused with no field and no branch class."""
    with pytest.raises(ValueError) as raised:
        validate_union(_SEED_FORM, 5, "LLMChatOp 'A' rowwise_seed")
    message = str(raised.value)
    assert message == ("LLMChatOp 'A' rowwise_seed: Input should be a valid dictionary")
