"""Generated source of the per-sample fan-out: one row becomes one per sample.

Read back by ``keyed_seed`` with each ``_NAME = <default>`` slot line replaced
by the real value, so the defaults keep this file valid, typed Python while the
emitted task holds the job's own constants. The helper functions below
``samples_for_row`` are shared with the keyed-seed program.
"""

import hashlib
import json

_SEEN: dict[str, int] = {}
_COLUMNS: list[tuple[str, int, list[str], str]] = []
_KEY_SLOT = 0
_KEY_PARTS: list[str] = []
_KEY_MISSING = ""
_KEY_NULL = ""
_SEED_LABEL = "__seed"
_SAMPLES = 1
_JOB_SEED = 0
_TEMPLATE_ID = ""
_ROUND = None
_SHARED = False
_DUPLICATE = ""
_MODULUS = 1


def samples_for_row(row):
    key = _drill(row[_KEY_SLOT], _KEY_PARTS, _KEY_MISSING)
    if key is None:
        raise ValueError(_KEY_NULL % (row[_KEY_SLOT],))
    if not _SHARED:
        _unique(key, _DUPLICATE)
    values = {
        label: _cell(row[slot], parts, missing)
        for label, slot, parts, missing in _COLUMNS
    }
    items = []
    for sample in range(_SAMPLES):
        value = values.copy()
        value[_SEED_LABEL] = _prf(
            _JOB_SEED, _TEMPLATE_ID, _ROUND, [key, sample], _MODULUS
        )
        items.append(value)
    return items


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
