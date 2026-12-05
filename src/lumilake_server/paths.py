"""Dotted paths shared by the parser, the dynamic driver and the runtime.

A dot path is an immutable tuple of components, spelled with ``.`` as its
separator, so a path composes, splits and compares by component instead of by
string prefix.
"""

from typing import Self


class DotPath:
    """An immutable dot-separated path, with ``pathlib.PurePath``'s API."""

    __slots__ = ("parts",)

    parts: tuple[str, ...]

    def __init__(self, *parts: str | Self) -> None:
        words: list[str] = []
        for part in parts:
            words.extend(part.parts if isinstance(part, DotPath) else part.split("."))
        object.__setattr__(self, "parts", tuple(word for word in words if word))

    def __getattr__(self, name: str) -> Self:
        if name.startswith("_"):
            raise AttributeError(name)
        return type(self)(*self.parts, name)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __str__(self) -> str:
        return ".".join(self.parts)

    def __repr__(self) -> str:
        return f"DotPath({str(self)!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DotPath) and self.parts == other.parts

    def __hash__(self) -> int:
        return hash(self.parts)

    def __add__(self, key: str | Self) -> Self:
        return type(self)(self, key)

    @property
    def name(self) -> str:
        return self.parts[-1]

    @property
    def parent(self) -> Self:
        return type(self)(*self.parts[:-1])

    def is_relative_to(self, other: Self) -> bool:
        return self.parts[: len(other.parts)] == other.parts

    def relative_to(self, other: Self) -> Self:
        if not self.is_relative_to(other):
            raise ValueError(f"{self} is not relative to {other}")
        return type(self)(*self.parts[len(other.parts) :])


ITEMS = DotPath("items")
"""The envelope's item list and the root of every declared item read."""

OUTPUT_FIELD = DotPath("output")
"""An item's rendered text field."""

VALUE_FIELD = DotPath("value")
"""An item's raw returned value field."""

WHOLE_OUTPUT = ITEMS.output
"""The declared path reading a producer's whole output."""

TABLE_PATH = ITEMS.table
"""The path carrying a SQL or agent retrieval's rows."""

CONTENT_PATH = ITEMS.content
"""The path carrying an s3 retrieval's rows."""

JSON_PATH = ITEMS.json
"""The path carrying a non-rows API task's result object."""

VALUE_ITEMS = DotPath("value").items
"""The item list inside a python step's value envelope."""

VALUE_WHOLE_OUTPUT = VALUE_ITEMS.output
"""The python step's whole result as one value."""

ITEM = DotPath("item")
"""An n8n reference to a node's whole item."""

ITEM_OUTPUT = ITEM.output
"""An n8n reference to a node's whole output."""

ITEM_JSON = ITEM.json
"""An n8n reference to a node's documented ``json`` payload."""

WHOLE_ITEM_FORMS = frozenset({ITEM, ITEM_JSON, ITEM_OUTPUT})
"""The n8n reference forms reading a node's whole item."""
