# The mounted Lambda runtime, which every generated task program loads.
import importlib.util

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
_raw_seed = _RUNTIME._raw_seed
materialize = _RUNTIME.materialize
_canonical_json = _RUNTIME._canonical_json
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
