"""Worker-side helpers for generated standalone Lambda and reshape tasks."""

import json
import math
import os
import re
from collections.abc import Callable, Iterable
from enum import StrEnum
from typing import Any, NotRequired, TypedDict

FAIL_KEY = "_fail"
_FENCE = re.compile(r"```[\w-]*\n(.*?)\n?```", re.DOTALL)


def fail_marker(op: str, reason: str) -> dict[str, Any]:
    """The value of a failed record: the op that failed and why."""
    return {FAIL_KEY: {"op": op, "reason": reason}}


def _is_marker(value: Any) -> bool:
    """Whether a decoded value is a marker, an object whose only key is ``_fail``."""
    return isinstance(value, dict) and list(value) == [FAIL_KEY]


def failure_of(value: Any) -> dict[str, Any] | None:
    """The marker a value carries, or ``None`` when its record is ok."""
    if _is_marker(value):
        return value
    if isinstance(value, str) and FAIL_KEY in value:
        try:
            decoded = json.loads(value)
        except ValueError:
            return None
        if _is_marker(decoded):
            return decoded
    return None


def carried_marker(row: Iterable[Any]) -> dict[str, Any] | None:
    """The first marker a row's cells or object fields carry, or ``None``."""
    for cell in row:
        marked = failure_of(cell)
        if marked is not None:
            return marked
        if isinstance(cell, dict):
            nested = next(
                (
                    marker
                    for marker in map(failure_of, cell.values())
                    if marker is not None
                ),
                None,
            )
            if nested is not None:
                return nested
    return None


def reject_reserved_key(
    value: Any, op: str, row: int | None = None, originals: tuple[Any, ...] = ()
) -> None:
    """Refuse a user value carrying the reserved ``_fail`` key."""
    if isinstance(value, dict) and FAIL_KEY in value:
        if any(value is original or value == original for original in originals):
            return
        where = f" for row {row}" if row is not None else ""
        raise ValueError(
            f"{op!r}{where} returned an object with the reserved {FAIL_KEY!r} key;"
            " failed records carry that key and user functions must not"
        )


class JoinHow(StrEnum):
    """Which keys a lowered join keeps."""

    INNER = "inner"
    LEFT = "left"
    FULL = "full"


class JoinCardinality(StrEnum):
    """How many rows of one key each input of a join may carry."""

    ONE_TO_ONE = "one_to_one"
    ONE_TO_MANY = "one_to_many"
    MANY_TO_MANY = "many_to_many"


class ReduceOnFail(StrEnum):
    """What a reduce step does with a group one of whose rows failed."""

    DROP_FAILED = "drop_failed"
    FAIL_GROUP = "fail_group"


class ExpandOnEmpty(StrEnum):
    """What an expand step does when its input holds no rows."""

    DROP = "drop"
    FAIL = "fail"


class OnMissing(StrEnum):
    """What a join or lookup does with a row whose key matches nothing."""

    NULL_FILL = "null_fill"
    FAIL_ROW = "fail_row"


class ParseFormat(StrEnum):
    """How a parse step reads one value: a JSON document or a regex match."""

    JSON = "json"
    REGEX = "regex"


class ParseOnFail(StrEnum):
    """What a parse step does with a value it cannot parse."""

    MARKER = "marker"
    RAW = "raw"


class ParsePayload(TypedDict):
    """The JSON a ParseOp task carries: its format, policy and pattern.

    The task crosses as JSON, so ``format`` and ``on_fail`` hold their enum's
    wire values; ``parse_row`` reads them through the enum.
    """

    format: str
    on_fail: str
    pattern: NotRequired[str]
    require: NotRequired[list[str]]
    flags: NotRequired[str]


def parse_row(spec: ParsePayload, text: Any) -> Any:
    """Parse one record's text by a ParseOp spec, raising ``ValueError`` on failure."""
    if ParseFormat(spec["format"]) is ParseFormat.REGEX:
        mask = 0
        for name, flag in (("i", re.IGNORECASE), ("s", re.DOTALL), ("m", re.MULTILINE)):
            if name in (spec.get("flags") or ""):
                mask |= flag
        match = re.compile(spec["pattern"], mask).search(str(text))
        if match is None:
            raise ValueError("pattern did not match")
        return match.groupdict()
    if not isinstance(text, str):
        raise ValueError(f"input {text!r} is not text")
    fenced = _FENCE.search(text)
    body = fenced.group(1) if fenced else text
    value = _decode_record(body)
    require = spec.get("require")
    if require:
        if not isinstance(value, dict):
            raise ValueError("require needs a JSON object, not a list")
        missing = next((key for key in require if key not in value), None)
        if missing is not None:
            raise ValueError(f"missing key '{missing}'")
    return value


def _decode_record(body: str) -> Any:
    """Decode the JSON record after any prose, which must end the reply."""
    decoder = json.JSONDecoder(strict=False)
    start = next((index for index, char in enumerate(body) if char in "{["), None)
    if start is None:
        raise ValueError("no JSON object")
    try:
        value, end = decoder.raw_decode(body, start)
    except ValueError:
        raise ValueError("no JSON object") from None
    if any(char in "{[" for char in body[end:]):
        raise ValueError("no JSON object")
    return value


def text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _walk_path(value: Any, parts: list[str], where: str) -> Any:
    for idx, part in enumerate(parts):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                raise ValueError(f"bad JSON at {where}")
        if (
            isinstance(value, dict)
            and list(value) == ["df"]
            and isinstance(value["df"], str)
        ):
            try:
                table = json.loads(value["df"])
            except ValueError:
                raise ValueError(f"bad JSON at {where}")
            if part not in table:
                raise ValueError(f"missing {part!r} at {where}")
            column = table[part]
            if not isinstance(column, dict):
                raise ValueError(f"missing {part!r} at {where}")
            value = [column[k] for k in sorted(column, key=int)]
            rest = parts[idx + 1 :]
            if rest:
                return [_walk_path(v, rest, where) for v in value]
            return value
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list):
            try:
                index = int(part)
            except (TypeError, ValueError):
                raise ValueError(f"list index must be an integer at {where}")
            if index < 0 or index >= len(value):
                raise ValueError(f"list index out of range at {where}")
            value = value[index]
        else:
            raise ValueError(f"missing {part!r} at {where}")
    return value


def _decoded_cell(value: Any) -> Any:
    """JSON object or array text becomes the value it holds; anything else passes."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        if isinstance(decoded, (dict, list)):
            return decoded
    return value


def _is_index(key: str) -> bool:
    """Whether ``key`` is a plain integer spelling, which sorts as an index."""
    digits = key[1:] if key[:1] in "+-" else key
    return digits.isdecimal()


def table_rows(table: dict[str, Any]) -> list[dict[str, Any]]:
    """A column-major table as one dict per row index, in index order."""
    rows: dict[str, dict[str, Any]] = {}
    for name, column in table.items():
        if not isinstance(column, dict):
            continue
        for index, value in column.items():
            rows.setdefault(index, {})[name] = value
    if all(_is_index(index) for index in rows):
        return [rows[index] for index in sorted(rows, key=int)]
    return [rows[index] for index in rows]


def _decoded_rows(value: Any, where: str) -> list[Any]:
    """The rows a decoded cell holds: a table's rows, a row, or a list of these."""
    if (
        isinstance(value, dict)
        and list(value) == ["df"]
        and isinstance(value["df"], str)
    ):
        try:
            table = json.loads(value["df"])
        except ValueError:
            raise ValueError(f"{where}: table is not JSON")
        if not isinstance(table, dict):
            raise ValueError(f"{where}: table is not a column table")
        return table_rows(table)
    if isinstance(value, list):
        rows: list[Any] = []
        for item in value:
            rows.extend(_decoded_rows(_decoded_cell(item), where))
        return rows
    return [value]


def _row_content(row: Any) -> Any:
    try:
        return row["json"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return row.get("text", row)


def serialized_table(value: Any) -> dict[str, Any] | None:
    """The ``column -> row index -> value`` table ``value`` holds, or ``None``."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if (
        isinstance(value, dict)
        and list(value) == ["df"]
        and isinstance(value["df"], str)
    ):
        try:
            table = json.loads(value["df"])
        except ValueError:
            return None
        if isinstance(table, dict):
            return table
    return None


def decode(value: Any) -> Any:
    """Decode a value before the function sees it: JSON parses, tables become rows."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        return decode(decoded) if isinstance(decoded, (dict, list)) else value
    if isinstance(value, dict):
        table = serialized_table(value)
        if table is None and "table" in value:
            table = serialized_table(value["table"])
        if table is not None:
            return table_rows(table)
    return value


def _rows(
    columns: list[list[Any]], plan: list[dict[str, Any]], op_id: str
) -> list[tuple[Any, ...]]:
    """The per-call rows of a decoded column set; a one-row column broadcasts."""
    n = max((len(c) for c in columns), default=1)
    for entry, col in zip(plan, columns):
        if len(col) not in (1, n):
            raise ValueError(
                f"{op_id}: input {entry.get('node', 'literal')!r} has {len(col)} rows;"
                f" expected 1 or {n}"
            )
    return [tuple(c[0] if len(c) == 1 else c[i] for c in columns) for i in range(n)]


def _keep(value: Any) -> Any:
    return value


def _finite_json(value: Any) -> Any:
    """A value held to json's own encoder plus the worker's non-finite rule."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(item) for item in value]
    return value


def canonical_result_text(value: Any) -> str:
    """A python step's return as the worker writes it into ``results.json``.

    The standalone path writes the return with stdlib json, reads it back, then
    serializes the worker's ``PythonResult`` (which maps non-finite floats to
    ``null`` and rejects a lone surrogate). Stdlib only: this module runs inside
    every task.
    """
    roundtripped = json.loads(json.dumps(value, allow_nan=True))
    envelope = {
        "result": {
            "ok": True,
            "task_type": "python",
            "exit_code": 0,
            "value": _finite_json(roundtripped),
            "metrics": {},
        }
    }
    text = json.dumps(envelope, ensure_ascii=False, allow_nan=False)
    text.encode("utf-8")
    return text


def _column(
    entry: dict[str, Any],
    inputs: dict[str, str],
    read: Callable[[Any], Any],
    stored: dict[str, str] | None = None,
) -> list[Any]:
    if entry.get("whole"):
        # A whole-cell column keeps each upstream value as it stands, so the function
        # renders the same text a rowwise chat renders for it.
        read = _keep
    if entry["kind"] == "literal":
        if "file" in entry:
            with open(entry["file"], encoding="utf-8") as fh:
                values = json.load(fh)
        else:
            values = entry["values"]
        return [read(v) for v in values]
    lane = entry.get("lane")
    if lane is not None:
        # A lane-selected read never resolves through this task's local stored
        # results: it must come from the mounted producer stage.
        with open(os.path.join(inputs[entry["node"]], "results.json")) as fh:
            envelope = json.load(fh)
        result = envelope.get("result", envelope)
        value = result.get("value") if isinstance(result, dict) else None
        lanes = value.get("lanes") if isinstance(value, dict) else None
        if not isinstance(lanes, dict) or not isinstance(lanes.get(lane), dict):
            consumer = entry.get("consumer", "this task")
            raise ValueError(
                f"upstream {entry['node']!r} has no lane {lane!r} for {consumer!r}"
            )
        result = lanes[lane]
        items = result.get("items")
    else:
        if stored is not None and entry["node"] in stored:
            envelope = json.loads(stored[entry["node"]])
        else:
            with open(os.path.join(inputs[entry["node"]], "results.json")) as fh:
                envelope = json.load(fh)
        result = envelope.get("result", envelope)
        items = result.get("items")
        if items is None and isinstance(result.get("value"), dict):
            items = result["value"].get("items")
    if items is None and isinstance(result.get("value"), dict):
        items = result["value"].get("items")
    if items is None and isinstance(result.get("text"), str):
        items = [{"output": result["text"]}]
    if not isinstance(items, list):
        raise ValueError(f"upstream {entry['node']!r} produced no items")
    path = entry.get("path")
    if path:
        parts = [part for part in re.split(r"[.\[\]]", path) if part]
        return [
            _walk_path(i, parts, f"{entry['node']} item {idx} path {path}")
            for idx, i in enumerate(items)
        ]
    if entry.get("flatten"):
        flat = []
        for i in items:
            if isinstance(i, dict) and "rows" in i:
                for row in i["rows"]:
                    flat.append(read(_row_content(row)))
            else:
                out = i["output"] if isinstance(i, dict) and "output" in i else i
                if isinstance(out, list):
                    flat.extend(read(v) for v in out)
                else:
                    flat.append(read(out))
        return flat
    output = [
        i["output"] if isinstance(i, dict) and "output" in i else i for i in items
    ]
    return [read(v) if failure_of(v) is None else v for v in output]
