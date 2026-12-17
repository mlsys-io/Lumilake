# The mounted Lambda runtime, which every generated task program loads.
import hashlib
import importlib.util
import json
import os
from typing import Any

_SPEC = importlib.util.spec_from_file_location("__MODULE__", "__MOUNT__")
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("cannot load the mounted runtime")
_RUNTIME = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RUNTIME)
text = _RUNTIME.text
_column = _RUNTIME._column
decode = _RUNTIME.decode
_walk_path = _RUNTIME._walk_path
_rows = _RUNTIME._rows
_decoded_cell = _RUNTIME._decoded_cell
_decoded_rows = _RUNTIME._decoded_rows
failure_of = _RUNTIME.failure_of
carried_marker = _RUNTIME.carried_marker
reject_reserved_key = _RUNTIME.reject_reserved_key
materialize = _RUNTIME.materialize
parse_row = _RUNTIME.parse_row
fail_marker = _RUNTIME.fail_marker
JoinHow = _RUNTIME.JoinHow
JoinCardinality = _RUNTIME.JoinCardinality
ReduceOnFail = _RUNTIME.ReduceOnFail
ExpandOnEmpty = _RUNTIME.ExpandOnEmpty
OnMissing = _RUNTIME.OnMissing
ParseFormat = _RUNTIME.ParseFormat
ParseOnFail = _RUNTIME.ParseOnFail
FAIL_KEY = _RUNTIME.FAIL_KEY

_D: Any = {"ensure_ascii": False, "separators": (",", ":"), "allow_nan": False}
_BAD = ("bearer ", "authorization", "lumid_data_token", "_fail")


def _bad(v: Any) -> bool:
    try:
        body = json.dumps(v, **_D).lower()
    except (TypeError, ValueError):
        return True
    return any(x in body for x in _BAD)


class Memo:
    def __init__(self, fn: str | None = None) -> None:
        self.id: str | None = None
        self.entries: dict[str, Any] = {}
        path = os.environ.get("LUMILAKE_MEMO_MOUNT")
        if not path or fn in ("seed_for_row", "samples_for_row"):
            return
        with open(path, encoding="utf-8") as fh:
            view = json.load(fh)
        fp = json.dumps(view["fingerprint"], sort_keys=True, **_D)
        self.id = hashlib.sha256(fp.encode()).hexdigest()
        self.entries = view["entries"]

    def key(self, unit: Any) -> str | None:
        if self.id is None:
            return None
        try:
            body = self.id + json.dumps(unit, **_D)
        except (TypeError, ValueError):
            return None
        return hashlib.sha256(body.encode()).hexdigest()

    def rec(self, key: str | None, served: bool, val: Any = None) -> Any:
        ok = key is not None and (served or not _bad(val))
        return (
            {"key": key, "disposition": "served" if served else "computed"}
            if ok
            else None
        )

    def one(self, unit: Any, fn: Any) -> tuple[Any, Any]:
        key = self.key(unit)
        hit = key is not None and key in self.entries
        val = self.entries[key] if key is not None and hit else fn()
        return val, self.rec(key, hit, val)

    def whole(self, plan: list[Any], inputs: dict[str, str], run: Any) -> Any:
        if self.id is None:
            return run()
        key = self.key([_column(e, inputs, lambda v: v) for e in plan])
        if key is not None and key in self.entries:
            return {"items": self.entries[key], "receipts": [self.rec(key, True)]}
        out = run()
        return {**out, "receipts": [self.rec(key, False, out["items"])]}
