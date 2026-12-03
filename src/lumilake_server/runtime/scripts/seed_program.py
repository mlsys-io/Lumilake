"""Generated source of the keyed-seed task: one row's seed from its key.

Read back by ``keyed_seed`` with each ``_NAME = <default>`` slot line replaced
by the real value, so the defaults keep this file valid, typed Python while the
emitted task holds the job's own constants. The helper functions below
``seed_for_row`` are shared with the per-sample program.
"""

import hashlib
import json

_SEEN: dict[str, int] = {}
_PARTS: list[str] = []
_MISSING = ""
_NULL = ""
_DUPLICATE = ""
_UNIQUE = True
_JOB_SEED = 0
_TEMPLATE_ID = ""
_ROUND = None
_MODULUS = 1


def seed_for_row(row):
    value = _drill(row[0], _PARTS, _MISSING)
    if value is None:
        raise ValueError(_NULL % (row[0],))
    if _UNIQUE:
        _unique(value, _DUPLICATE)
    return _prf(_JOB_SEED, _TEMPLATE_ID, _ROUND, value, _MODULUS)


def _drill(cell, parts, missing):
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


def _cell(cell, parts, missing):
    if not parts:
        return cell
    return _drill(cell, parts, missing)


def _unique(value, duplicate):
    identity = json.dumps(value, sort_keys=True, separators=(",", ":"))
    seen = _SEEN.get(identity)
    if seen is not None:
        raise ValueError(duplicate % (seen, len(_SEEN)))
    _SEEN[identity] = len(_SEEN)


def _prf(job_seed, template_id, round_number, value, modulus):
    payload = json.dumps(
        [job_seed, template_id, round_number, value],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % modulus
