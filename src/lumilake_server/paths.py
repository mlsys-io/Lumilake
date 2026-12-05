"""Result-path and envelope keys shared by the parser, the dynamic driver and
the runtime.

A runtime result is a list of items, each an envelope holding an item's rendered
``output`` and, for a Lambda step, the raw ``value`` it returned. A consumer
reads an item through a declared dotted path rooted at ``items``. The names here
are the wire spellings; a literal that names one of them belongs in this module.
"""

ITEMS = "items"
"""The envelope's item list, the whole item list a declared path reads, and the
root every declared read of one item's fields starts with."""

OUTPUT_FIELD = "output"
"""An item's rendered text field."""

VALUE_FIELD = "value"
"""An item's raw returned value field."""

WHOLE_OUTPUT = f"{ITEMS}.{OUTPUT_FIELD}"
"""The declared path that reads a producer's whole output."""

TABLE_PATH = f"{ITEMS}.table"
"""The path carrying a SQL or agent retrieval's rows."""

CONTENT_PATH = f"{ITEMS}.content"
"""The path carrying an s3 retrieval's rows."""

JSON_PATH = f"{ITEMS}.json"
"""The path carrying a non-rows API task's result object."""

VALUE_ITEMS = f"{VALUE_FIELD}.{ITEMS}"
"""The item list inside a python step's value envelope."""

VALUE_WHOLE_OUTPUT = f"{VALUE_ITEMS}.{OUTPUT_FIELD}"
"""The python step's whole result as one value."""

ITEMS_PREFIX = f"{ITEMS}."
"""The dotted root every declared read of one item's fields starts with."""

VALUE_PREFIX = f"{VALUE_FIELD}."
"""The dotted root of the value envelope a python step returns."""

WHOLE_OUTPUT_PREFIX = f"{WHOLE_OUTPUT}."
"""The dotted prefix of a declared read of one field of a producer's output."""

ITEM = "item"
"""An n8n reference to a node's whole item."""

ITEM_OUTPUT = f"{ITEM}.{OUTPUT_FIELD}"
"""An n8n reference to a node's whole output."""

ITEM_JSON = f"{ITEM}.json"
"""An n8n reference to a node's documented ``json`` payload."""

ITEM_PREFIX = f"{ITEM}."
"""The dotted root of an n8n reference to one item's fields."""

ITEM_OUTPUT_PREFIX = f"{ITEM_OUTPUT}."
"""The dotted prefix of an n8n ``item.output`` reference to one field."""

ITEM_JSON_PREFIX = f"{ITEM_JSON}."
"""The dotted prefix of an n8n ``item.json`` reference to one field."""

WHOLE_ITEM_FORMS = frozenset({ITEM, ITEM_JSON, ITEM_OUTPUT})
"""The n8n reference forms that read a node's whole item."""


def items_parts(path: str) -> tuple[str, ...]:
    """The dotted segments below a declared path's ``items.`` root."""
    return tuple(path[len(ITEMS_PREFIX) :].split("."))
