"""Shared helpers used by both the n8n and YAML parsers.

Both parsers derive op ids through :func:`make_id` so that equivalent
workflows compile to byte-identical ``_id`` values for the same input,
regardless of process or interpreter. The suffix is a deterministic
:func:`hashlib.blake2b` digest (not the hash-randomized built-in
:func:`hash`).

Anything that is specific to the n8n wire format lives in
:mod:`lumilake_server.parser.n8n` — this module stays neutral.
"""

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any

from lumilake_server.ops.entries import OpEntry
from lumilake_server.parser.ids import make_id as make_id
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan


@dataclass
class ParsedGraphSpec:
    """One parser graph: its serialized ops, its inputs and its authored op ids."""

    graph: dict[str, dict[str, Any]]
    inputs: dict[str, list[str]]
    authored: dict[str, str] = dataclass_field(default_factory=dict)


@dataclass
class ParsedGraph:
    """One graph a parser produced: its typed ops by internal id, and its inputs."""

    ops: dict[str, OpEntry]
    inputs: dict[str, list[str]]
    seed: int = 0
    row_repeats: dict[str, RowRepeatPlan] = dataclass_field(default_factory=dict)
    """The keyed row-repeat plans, keyed by each repeat's internal id."""
