"""Dotted paths shared by the parser, the dynamic driver and the runtime.

A dot path is an immutable tuple of components spelled with ``.`` and, for a
position, ``[i]``; a path composes, splits and compares by component.
"""

import re
from typing import Self

_SEGMENT = re.compile(r"^([^\[\]]*)(?:\[(\d+)\])?$")


def _parse(text: str) -> tuple[str | int, ...]:
    """The components of one dotted spelling, ``[n]`` after a name as its index.

    A dot stands between two components, so an empty segment between two
    separators is malformed; a caller that tolerates one strips it first."""
    if not text:
        return ()
    parts: list[str | int] = []
    for segment in text.split("."):
        if not segment:
            raise ValueError(f"malformed path {text!r}")
        match = _SEGMENT.match(segment)
        if match is None:
            raise ValueError(f"malformed path segment {segment!r} in {text!r}")
        name, index = match.groups()
        if not name and index is None:
            raise ValueError(f"malformed path segment {segment!r} in {text!r}")
        if name:
            parts.append(name)
        if index is not None:
            parts.append(int(index))
    return tuple(parts)


class DotPath:
    """An immutable dot-separated path, with ``pathlib.PurePath``'s API."""

    __slots__ = ("parts",)

    parts: tuple[str | int, ...]

    def __init__(self, *parts: str | int | Self) -> None:
        words: list[str | int] = []
        for part in parts:
            if isinstance(part, DotPath):
                words.extend(part.parts)
            elif isinstance(part, int):
                words.append(part)
            else:
                words.extend(_parse(part))
        object.__setattr__(self, "parts", tuple(words))

    def __getattr__(self, name: str) -> Self:
        if name.startswith("_"):
            raise AttributeError(name)
        return type(self)(self, name)

    def __getitem__(self, index: int) -> Self:
        return type(self)(self, index)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __int__(self) -> int:
        """The one index a single-part path holds."""
        (part,) = self.parts
        if not isinstance(part, int):
            raise TypeError(f"{self!r} holds no single index")
        return part

    def as_dotted(self) -> str:
        """The wire spelling: components joined by ``.``, an index in brackets."""
        text = ""
        for part in self.parts:
            if isinstance(part, int):
                text += f"[{part}]"
            elif text:
                text += f".{part}"
            else:
                text = part
        return text

    def __str__(self) -> str:
        return self.as_dotted()

    def __repr__(self) -> str:
        return f"DotPath({self.as_dotted()!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DotPath) and self.parts == other.parts

    def __hash__(self) -> int:
        return hash(self.parts)

    def __add__(self, key: str | int | Self) -> Self:
        return type(self)(self, key)

    @property
    def name(self) -> str:
        """The last component, an index spelled as its number."""
        return str(self.parts[-1])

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

VALUE_ITEMS = VALUE_FIELD.items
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
