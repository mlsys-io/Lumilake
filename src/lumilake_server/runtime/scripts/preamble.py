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
_stage_result = _RUNTIME._stage_result
_result_body = _RUNTIME._result_body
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
_MOUNT_ENV = "LUMILAKE_MEMO_MOUNT"
_JSON_OPTIONS: dict[str, Any] = {
    "ensure_ascii": False,
    "separators": (",", ":"),
    "allow_nan": False,
}
_SENSITIVE_MARKERS = ("bearer ", "authorization", "lumid_data_token", "_fail")


def raw(value: Any) -> Any:
    return value


class Memo:
    def __init__(self) -> None:
        self.id: str | None = None
        self.entries: dict[str, Any] = {}
        view_path = os.environ.get(_MOUNT_ENV)
        if view_path:
            try:
                with open(view_path, encoding="utf-8") as view_file:
                    view = json.load(view_file)
                entries, fingerprint = view["entries"], view["fingerprint"]
                if isinstance(entries, dict) and isinstance(fingerprint, dict):
                    identity = json.dumps(fingerprint, sort_keys=True, **_JSON_OPTIONS)
                    self.id = hashlib.sha256(identity.encode()).hexdigest()
                    self.entries = entries
            except (OSError, ValueError, KeyError, TypeError):
                pass

    def key(self, unit: Any) -> str | None:
        if self.id is None:
            return None
        try:
            text = self.id + json.dumps(unit, **_JSON_OPTIONS)
            return hashlib.sha256(text.encode()).hexdigest()
        except (TypeError, ValueError, UnicodeEncodeError):
            return None

    def cached(self, key: str | None) -> tuple[bool, Any]:
        if key is not None and key in self.entries:
            return True, self.entries[key]
        return False, None

    def receipt(
        self, key: str | None, served: bool, value: Any = None
    ) -> dict[str, str] | None:
        if not key:
            return None
        try:
            encoded = json.dumps(value, **_JSON_OPTIONS).lower()
            sensitive = any(marker in encoded for marker in _SENSITIVE_MARKERS)
        except (TypeError, ValueError):
            sensitive = True
        if served:
            return {"key": key, "disposition": "served"}
        if sensitive:
            return None
        return {"key": key, "disposition": "computed"}

    def compute_unit(self, unit: Any, compute: Any) -> tuple[Any, Any]:
        key = self.key(unit)
        hit, cached = self.cached(key)
        value = cached if hit else compute()
        return value, self.receipt(key, hit, value)

    def whole(self, plan: list[Any], inputs: dict[str, str], run: Any) -> Any:
        if self.id is None:
            return run()
        key = self.key([_column(entry, inputs, raw) for entry in plan])
        hit, cached = self.cached(key)
        result = {"items": cached} if hit else run()
        return {**result, "receipts": [self.receipt(key, hit, result["items"])]}
