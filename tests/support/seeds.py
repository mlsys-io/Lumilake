"""The documented keyed-seed formula, for tests that check a generated draw."""

import hashlib
import json
from typing import Any


def documented_seed(
    keys: list[Any], seed: int, op_id: str, round_number: int | None
) -> list[int]:
    """The docs/OPS.md seed formula."""

    def seed_for_key(key: Any) -> int:
        text = json.dumps(
            [seed, op_id, round_number, key], sort_keys=True, separators=(",", ":")
        )
        return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % 2**31

    return [seed_for_key(key) for key in keys]
