"""The helpers the generated seed and sample programs share.

Each program is read back as text and rendered into a task, and this module is
spliced into it in place of the ``.seed_helpers`` import, so the emitted task is
one standalone script and the helpers are type-checked here.
"""

import hashlib
import json
from typing import Any


def seed_drill(cell: Any, parts: list[str], missing: str) -> Any:
    """One row's key or column, drilled through the declared parts."""
    value = cell
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            decoded = value
        if isinstance(decoded, (dict, list)):
            value = decoded
    for part in parts:
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise ValueError(missing % (cell,))
    return value


def seed_cell(cell: Any, parts: list[str], missing: str) -> Any:
    """A column value, drilled only when the column declares parts."""
    if not parts:
        return cell
    return seed_drill(cell, parts, missing)


def seed_unique(seen: dict[str, int], value: Any, duplicate: str) -> None:
    """Refuse a key this task already drew, unless the form shares them."""
    identity = json.dumps(value, sort_keys=True, separators=(",", ":"))
    first = seen.get(identity)
    if first is not None:
        raise ValueError(duplicate % (first, len(seen)))
    seen[identity] = len(seen)


def seed_prf(
    job_seed: int,
    template_id: str,
    round_number: int | None,
    value: Any,
    modulus: int,
) -> int:
    """The one seed this job draws for one ``(op, round, key)``."""
    payload = json.dumps(
        [job_seed, template_id, round_number, value],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % modulus
