# The mounted Lambda runtime, which every generated task program loads.
import hashlib
import importlib.util
import json
import os
from pathlib import Path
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


class Memo:
    def __init__(self, fn: str | None = None) -> None:
        self.id: str | None = None
        self.entries: dict[str, Any] = {}
        p = os.environ.get("LUMILAKE_MEMO_MOUNT")
        if p and fn not in ("seed_for_row", "samples_for_row"):
            try:
                v = json.loads(Path(p).read_text(encoding="utf-8"))
                e, fp = v["entries"], v["fingerprint"]
                if type(e) is dict and type(fp) is dict:
                    d = json.dumps(fp, sort_keys=True, **_D).encode()
                    self.id = hashlib.sha256(d).hexdigest()
                    self.entries = e
            except (OSError, ValueError, KeyError, TypeError):
                pass

    def key(self, u: Any) -> str | None:
        try:
            b = (str(self.id) + json.dumps(u, **_D)).encode()
            return hashlib.sha256(b).hexdigest() if self.id else None
        except (TypeError, ValueError, UnicodeEncodeError):
            return None

    def rec(self, k: str | None, s: bool, val: Any = None) -> Any:
        try:
            b = json.dumps(val, **_D).lower()
            bad = any(x in b for x in ("bearer ", "authorization", "lumid", "_fail"))
        except (TypeError, ValueError):
            bad = True
        d = {"key": k, "disposition": "served" if s else "computed"}
        return d if k and (s or not bad) else None

    def one(self, u: Any, fn: Any) -> tuple[Any, Any]:
        k = self.key(u)
        hit = k is not None and k in self.entries
        v = self.entries[k] if k is not None and hit else fn()
        return v, self.rec(k, hit, v)

    def whole(self, plan: list[Any], inputs: dict[str, str], run: Any) -> Any:
        if self.id is None:
            return run()
        k = self.key([_column(e, inputs, lambda v: v) for e in plan])
        hit = k is not None and k in self.entries
        o = {"items": self.entries[k]} if hit and k is not None else run()
        return {**o, "receipts": [self.rec(k, hit, o["items"])]}
