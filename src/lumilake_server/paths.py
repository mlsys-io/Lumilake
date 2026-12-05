"""Result-path and envelope keys shared by the parser, the dynamic driver and
the runtime.

A runtime result is a list of items, each an envelope holding an item's rendered
``output`` and, for a Lambda step, the raw ``value`` it returned. A consumer
reads an item through a declared dotted path rooted at ``items``. The names here
are the wire spellings; a literal that names one of them belongs in this module.
"""

ITEMS_FIELD = "items"
"""The envelope's item list."""

OUTPUT_FIELD = "output"
"""An item's rendered text field."""

VALUE_FIELD = "value"
"""An item's raw returned value field."""

ITEMS = "items"
"""The declared path that reads a producer's whole item list."""

ITEMS_PREFIX = "items."
"""The dotted root every declared read of one item's fields starts with."""

VALUE_PREFIX = "value."
"""The dotted root of the value envelope a python step returns."""

VALUE_ITEMS = "value.items"
"""The item list inside a python step's value envelope."""

VALUE_ITEMS_PREFIX = "value.items."
"""The dotted root of the item list inside a python step's value envelope."""

VALUE_WHOLE_OUTPUT = "value.items.output"
"""The python step's whole result as one value."""

WHOLE_OUTPUT = "items.output"
"""The declared path that reads a producer's whole output."""

WHOLE_OUTPUT_PREFIX = "items.output."
"""The dotted prefix of a declared read of one field of a producer's output."""

TABLE_PATH = "items.table"
"""The path carrying a SQL or agent retrieval's rows."""

CONTENT_PATH = "items.content"
"""The path carrying an s3 retrieval's rows."""

JSON_RESULT = "items.json"
"""The path carrying a non-rows API task's result object."""

ROWS_PREFIX = "items.rows"
"""The dotted prefix of an API rowwise task's grouped result."""

API_ROWS_CHOICE = "items.rows.json.choices[0].message.content"
"""The content path of an API rowwise task's grouped result."""

API_ITEM_CHOICE = "items.json.choices[0].message.content"
"""The content path of a non-rows API task's result object."""

ITEM = "item"
"""An n8n reference to a node's whole item."""

ITEM_PREFIX = "item."
"""The dotted root of an n8n reference to one item's fields."""

ITEM_JSON = "item.json"
"""An n8n reference to a node's documented ``json`` payload."""

ITEM_JSON_PREFIX = "item.json."
"""The dotted prefix of an n8n ``item.json`` reference to one field."""

ITEM_OUTPUT = "item.output"
"""An n8n reference to a node's whole output."""

ITEM_OUTPUT_PREFIX = "item.output."
"""The dotted prefix of an n8n ``item.output`` reference to one field."""

WHOLE_ITEM_FORMS = frozenset({ITEM, ITEM_JSON, ITEM_OUTPUT})
"""The n8n reference forms that read a node's whole item."""


def items_parts(path: str) -> tuple[str, ...]:
    """The dotted segments below a declared path's ``items.`` root."""
    return tuple(path[len(ITEMS_PREFIX) :].split("."))


def under_items(path: str) -> bool:
    """Whether a declared path names the item list or a field inside it."""
    return path.startswith(ITEMS)
