import pytest

from lumilake_server.paths import DotPath


def test_attribute_access_appends_a_component() -> None:
    assert DotPath("items").output == DotPath("items.output")


def test_add_appends_a_key_or_a_dotted_string() -> None:
    assert DotPath("items.output") + "score" == DotPath("items.output.score")
    assert DotPath("items.output") + "a.b" == DotPath("items.output.a.b")
    assert DotPath("items") + DotPath("output") == DotPath("items.output")


def test_relative_to_returns_the_component_tail() -> None:
    assert DotPath("items.output.score").relative_to(DotPath("items")).parts == (
        "output",
        "score",
    )


def test_relative_to_rejects_a_non_component_prefix() -> None:
    assert not DotPath("items.outputs").is_relative_to(DotPath("items.output"))
    with pytest.raises(ValueError):
        DotPath("items.outputs").relative_to(DotPath("items.output"))


def test_str_and_repr_use_the_dotted_spelling() -> None:
    assert str(DotPath("items", "output")) == "items.output"
    assert repr(DotPath("items.output")) == "DotPath('items.output')"


def test_equality_and_hash_are_by_component() -> None:
    assert DotPath("items.output") == DotPath("items", "output")
    assert hash(DotPath("items.output")) == hash(DotPath("items", "output"))
    assert DotPath("items.output") != "items.output"
