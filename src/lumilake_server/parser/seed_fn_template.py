"""Source template for the generated keyed-seed row function.

This file is the literal source of the row function a key form generates
(``parser/keyed_seed.py``). ``keyed_seed.seed_source`` reads it as text, slices
it from its first import to the end of ``seed_for_row``, and fills in the
values for that op. So the module is linted and type-checked as any other,
while the task runs a function one line for line with this one, bar the values
filled in. Lint requires some annotations the task's namespace cannot carry,
so those declarations sit below the slice and never reach the task.
"""

import hashlib
import json

_SEEN: dict[str, int] = {}


def seed_for_row(row):
    value = row[0]
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            decoded = value
        if isinstance(decoded, (dict, list)):
            value = decoded
    for part in __KEY_PARTS__:
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise ValueError(__MISSING__ % (row[0],))
    if value is None:
        raise ValueError(__NULL__ % (row[0],))
    if __UNIQUE__:
        identity = json.dumps(value, sort_keys=True, separators=(",", ":"))
        seen = _SEEN.get(identity)
        if seen is not None:
            raise ValueError(__DUPLICATE__ % (seen, len(_SEEN)))
        _SEEN[identity] = len(_SEEN)
    payload = json.dumps(
        [__JOB_SEED__, __TEMPLATE_ID__, __ROUND_NUMBER__, value],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % __MODULUS__


# The names ``seed_source`` fills in; each is replaced per rendered function.
__KEY_PARTS__: list[str] = []
__MISSING__: str = ""
__NULL__: str = ""
__DUPLICATE__: str = ""
__UNIQUE__: bool = True
__JOB_SEED__: int = 0
__TEMPLATE_ID__: str = ""
__ROUND_NUMBER__: int | None = None
__MODULUS__: int = 0
