import pytest

from lumilake_server.paths import DotPath


def test_attribute_access_appends_a_component() -> None:
    assert DotPath("items").output == DotPath("items.output")


def test_add_appends_a_key_or_a_dotted_string() -> None:
    assert DotPath("items.output") + "score" == DotPath("items.output.score")
    assert DotPath("items.output") + "a.b" == DotPath("items.output.a.b")
    assert DotPath("items") + DotPath("output") == DotPath("items.output")


def test_an_index_appends_as_a_position() -> None:
    assert DotPath("value").items[0].output.parts == ("value", "items", 0, "output")
    assert DotPath("items")[2] == DotPath("items[2]")
    assert DotPath("items")[2].name == "2"


def test_as_dotted_puts_an_index_in_brackets() -> None:
    assert DotPath("value").items[0].output.as_dotted() == "value.items[0].output"
    assert DotPath("items").output.as_dotted() == "items.output"


def test_parsing_reads_indexes_back() -> None:
    dotted = DotPath("choices[0].message")
    assert dotted.parts == ("choices", 0, "message")
    assert dotted.as_dotted() == "choices[0].message"
    assert DotPath("value") + "items[1].output" == DotPath("value.items[1].output")


def test_a_malformed_index_is_refused() -> None:
    for text in ("a[x]", "a[0", "a]"):
        with pytest.raises(ValueError):
            DotPath(text)


def test_relative_to_returns_the_component_tail() -> None:
    assert DotPath("items.output.score").relative_to(DotPath("items")).parts == (
        "output",
        "score",
    )


def test_relative_to_rejects_a_non_component_prefix() -> None:
    assert not DotPath("items.outputs").is_relative_to(DotPath("items.output"))
    with pytest.raises(ValueError):
        DotPath("items.outputs").relative_to(DotPath("items.output"))


def test_as_dotted_and_repr_use_the_wire_spelling() -> None:
    assert DotPath("items", "output").as_dotted() == "items.output"
    assert DotPath("items[2]").as_dotted() == "items[2]"
    assert repr(DotPath("items.output")) == "DotPath('items.output')"


def test_equality_and_hash_are_by_component() -> None:
    assert DotPath("items.output") == DotPath("items", "output")
    assert hash(DotPath("items.output")) == hash(DotPath("items", "output"))
    assert DotPath("items.output") != "items.output"
