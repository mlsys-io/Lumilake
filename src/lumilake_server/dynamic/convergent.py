"""Server-owned convergence for an opt-in convergent ``RepeatOp``.

A workflow opts in with one top-level ``RepeatOp`` carrying a typed
``until_settled`` declaration: the row key, its active flag and its settled
flag. The server keeps the prefix, the body and the tail; each round is an
ordinary FlowMesh job (first round: prefix plus body; later rounds: body only;
final job: tail when the carry has settled). Unannotated workflows keep their
current unrolling.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lumilake_server.dynamic.blocks import INPUT_NODE_ID
from lumilake_server.parser.common import ParsedGraph
from lumilake_server.parser.constructs import (
    INPUT_REF,
    DocumentOp,
    RepeatOp,
    UntilSettled,
)

MAX_SETTLE_ROUNDS = 16


def is_convergent_repeat(entry: Any) -> bool:
    return isinstance(entry, RepeatOp) and entry.until_settled is not None


def convergent_payload_spec(payload: Any) -> dict[str, Any] | None:
    """The single annotated repeat entry of a YAML payload, or None.

    Raises ValueError when more than one top-level repeat opts in or when the
    opt-in repeats are not exactly one.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("ops"), list):
        return None
    repeats = [
        entry
        for entry in payload["ops"]
        if isinstance(entry, dict)
        and entry.get("op") == "RepeatOp"
        and entry.get("until_settled") is not None
    ]
    if not repeats:
        return None
    if len(repeats) != 1:
        raise ValueError(
            "a convergent workflow takes exactly one RepeatOp with until_settled"
        )
    return repeats[0]


@dataclass(frozen=True)
class ConvergentPlan:
    """The validated parts of one convergent workflow."""

    repeat_id: str
    times: int
    until: UntilSettled
    prefix: tuple[DocumentOp, ...]
    body: tuple[DocumentOp, ...]
    tail: tuple[DocumentOp, ...]
    body_output: str
    repeat: RepeatOp
    outputs: tuple[Any, ...] = ()
    seed: int = 0
    parallel_capable: bool = False


def validate_convergent(
    ops: Sequence[DocumentOp], inputs: dict[str, list[str]], outputs: Sequence[Any]
) -> ConvergentPlan | None:
    """Validate the convergent shape before any dispatch; None when unannotated."""
    annotated = [entry for entry in ops if is_convergent_repeat(entry)]
    repeats = [entry for entry in ops if isinstance(entry, RepeatOp)]
    if not annotated:
        return None
    if len(repeats) != 1 or len(annotated) != 1:
        raise ValueError("a convergent workflow takes exactly one top-level RepeatOp")
    repeat = repeats[0]
    if ops.index(repeat) is None:
        raise ValueError("until_settled RepeatOp must be a top-level op")
    if repeat.times < 1 or repeat.times > MAX_SETTLE_ROUNDS:
        raise ValueError(
            f"RepeatOp '{repeat.id}' times must be between 1 and {MAX_SETTLE_ROUNDS}"
        )
    until = repeat.until_settled
    if until is None:
        return None
    position = list(ops).index(repeat)
    prefix = tuple(ops[:position])
    tail = tuple(ops[position + 1 :])
    body = tuple(repeat.body)
    body_ids = {entry.id for entry in body}
    outside_ids = {entry.id for entry in prefix} | {entry.id for entry in tail}
    for entry in tail:
        refs = _entry_refs(entry)
        if refs & body_ids:
            raise ValueError(f"tail op '{entry.id}' reads a body id of '{repeat.id}'")
    for entry in prefix:
        refs = _entry_refs(entry)
        if repeat.id in refs:
            raise ValueError(f"prefix op '{entry.id}' reads '{repeat.id}'")
        if refs & body_ids:
            raise ValueError(f"prefix op '{entry.id}' reads a body id of '{repeat.id}'")
    for entry in body:
        refs = _entry_refs(entry) - {INPUT_REF}
        for ref in refs:
            if ref in outside_ids or ref in {e.id for e in prefix}:
                raise ValueError(
                    f"body op '{entry.id}' reads '{ref}' outside the repeat"
                )
            if ref == INPUT_NODE_ID or ref in inputs:
                continue
            if ref not in body_ids:
                raise ValueError(f"body op '{entry.id}' reads unknown id '{ref}'")
    if repeat.input not in {e.id for e in prefix} | set(inputs):
        raise ValueError(
            f"RepeatOp '{repeat.id}' input '{repeat.input}' must be a workflow"
            " input or a prefix op"
        )
    if repeat.output not in body_ids:
        raise ValueError(
            f"RepeatOp '{repeat.id}' output '{repeat.output}' is not a body id"
        )
    for name in repeat.exports:
        if name not in body_ids:
            raise ValueError(f"RepeatOp '{repeat.id}' export '{name}' is not a body id")
    prefix_ids = {entry.id for entry in prefix}
    tail_ids = {entry.id for entry in tail}
    for entry in tail:
        refs = _entry_refs(entry) - {INPUT_REF}
        for ref in refs:
            if ref == repeat.id or ref in body_ids:
                if ref in body_ids and ref not in prefix_ids:
                    raise ValueError(f"tail op '{entry.id}' reads body id '{ref}'")
                continue
            if ref in inputs or ref in prefix_ids or ref in tail_ids:
                continue
            if ref not in tail_ids:
                raise ValueError(f"tail op '{entry.id}' reads unknown id '{ref}'")
    for entry in prefix:
        refs = _entry_refs(entry) - {INPUT_REF}
        for ref in refs:
            if ref in inputs or ref in prefix_ids:
                continue
            if ref in tail_ids or ref in body_ids or ref == repeat.id:
                raise ValueError(
                    f"prefix op '{entry.id}' reads '{ref}' outside the prefix"
                )
    allowed_output_refs = inputs.keys() | prefix_ids | tail_ids | {repeat.id}
    for out in outputs:
        if out.ref in body_ids and out.ref not in prefix_ids:
            raise ValueError(f"output '{out.name}' reads body id '{out.ref}'")
        if out.ref not in allowed_output_refs:
            raise ValueError(f"output '{out.name}' reads unknown id '{out.ref}'")
    if any(entry.id == repeat.id for entry in prefix + tail):
        raise ValueError(f"duplicate id '{repeat.id}'")
    return ConvergentPlan(
        repeat_id=repeat.id,
        times=repeat.times,
        until=until,
        prefix=prefix,
        body=body,
        tail=tail,
        body_output=repeat.output,
        repeat=repeat,
        outputs=tuple(outputs),
    )


def _entry_refs(entry: DocumentOp) -> set[str]:
    """Every id an entry names through its inputs and bound fields."""
    refs = set(entry.inputs)
    try:
        dumped = entry.model_dump(exclude_unset=True, exclude={"id", "op"})
    except Exception:
        return refs

    def walk(value: Any) -> None:
        if isinstance(value, str):
            refs.add(value)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)

    walk(dumped)
    return refs


def _rename_entry(entry: DocumentOp, rename: Mapping[str, str]) -> DocumentOp:
    """``entry`` with inputs, messages and bound refs renamed; ids kept."""
    if not rename:
        return entry
    dumped = entry.model_dump(exclude_unset=True)
    dumped["inputs"] = [rename.get(ref, ref) for ref in entry.inputs]
    for field in (
        "messages_ref",
        "rowwise_messages",
        "messages",
        "input",
        "content",
        "prompt",
        "query",
        "candidates",
        "image_source",
    ):
        value = dumped.get(field)
        if isinstance(value, str) and value in rename:
            dumped[field] = rename[value]
    if isinstance(dumped.get("format_args"), list):
        dumped["format_args"] = [rename.get(r, r) for r in dumped["format_args"]]
    if isinstance(dumped.get("format_kwargs"), dict):
        dumped["format_kwargs"] = {
            k: rename.get(v, v) for k, v in dumped["format_kwargs"].items()
        }
    if isinstance(dumped.get("attach"), dict):
        dumped["attach"] = {k: rename.get(v, v) for k, v in dumped["attach"].items()}
    for table in ("aggregate_table", "rowwise_columns"):
        if isinstance(dumped.get(table), list):
            for col in dumped[table]:
                if isinstance(col, dict) and isinstance(col.get("node"), str):
                    col["node"] = rename.get(col["node"], col["node"])
    if isinstance(dumped.get("data_spec"), dict):
        for param in dumped["data_spec"].get("params") or []:
            if isinstance(param, dict) and isinstance(param.get("node"), str):
                param["node"] = rename.get(param["node"], param["node"])
    if isinstance(dumped.get("prompt"), dict):
        kwargs = dumped["prompt"].get("format_kwargs")
        if isinstance(kwargs, dict):
            dumped["prompt"] = {
                **dumped["prompt"],
                "format_kwargs": {
                    key: rename.get(value, value) for key, value in kwargs.items()
                },
            }
    if isinstance(dumped.get("messages"), list):
        messages = []
        for message in dumped["messages"]:
            if (
                isinstance(message, dict)
                and isinstance(message.get("content"), str)
                and message["content"] in rename
            ):
                message = {**message, "content": rename[message["content"]]}
            messages.append(message)
        dumped["messages"] = messages
    return type(entry).model_validate(dumped)


def build_convergent_graph(
    plan: ConvergentPlan,
    *,
    iteration: int,
    graph_name: str,
    carried_prefix: Mapping[str, list[str]] | None,
    inputs: dict[str, list[str]],
    job_seed: int = 0,
) -> tuple[ParsedGraph, dict[str, str]]:
    """One child graph: first round runs prefix plus one body copy; later
    rounds run only the body, reading carried prefix values as inputs.

    Returns the graph and the map from public id to exported output name.
    """
    from lumilake_server.ops.entries import OpType, OutputOpEntry, op_id_prefix
    from lumilake_server.parser.common import make_id
    from lumilake_server.parser.lowering import lower_workflow
    from lumilake_server.parser.repeat import iteration_copies

    repeat = plan.repeat
    source = repeat.input
    if iteration > 1:
        if carried_prefix is None:
            raise ValueError("later rounds need carried prefix values")
        missing = [entry.id for entry in plan.prefix if entry.id not in carried_prefix]
        if missing:
            raise ValueError(f"round {iteration} missing carried prefix {missing}")
    copies, body_rename = iteration_copies(repeat, iteration, source)
    prefix = list(plan.prefix) if iteration == 1 else []
    rename = dict(body_rename)
    rename[INPUT_REF] = source
    rename.update({entry.id: entry.id for entry in plan.prefix})
    body = [_rename_entry(copy, rename) for copy in copies]
    used_refs = set()
    for entry in [*prefix, *body]:
        used_refs |= _entry_refs(entry)
    bound_inputs: dict[str, list[str]] = {
        key: list(values) for key, values in inputs.items() if key in used_refs
    }
    if iteration > 1:
        assert carried_prefix is not None
        for entry in plan.prefix:
            if entry.id in used_refs:
                bound_inputs[entry.id] = _prefix_values(entry, carried_prefix[entry.id])
    from lumilake_server.parser.repeat import CopyIdentity

    body_copies = {
        body_rename[entry.id]: CopyIdentity(repeat.id, iteration, entry.id)
        for entry in repeat.body
    }
    lowered = lower_workflow(
        [*prefix, *body],
        bound_inputs,
        [],
        graph_name,
        job_seed=job_seed,
        copies=body_copies,
    )
    exported: list[tuple[str, str, str]] = []
    if iteration == 1:
        exported.extend((entry.id, entry.id, entry.op) for entry in plan.prefix)
    body_types = {entry.id: entry.op for entry in repeat.body}
    for public_id in [repeat.output, *repeat.exports]:
        if public_id not in body_types:
            raise ValueError(
                f"RepeatOp '{repeat.id}' exports '{public_id}', not a body id"
            )
        exported.append((public_id, body_rename[public_id], body_types[public_id]))
    graph_ops = dict(lowered.ops)
    outputs: dict[str, str] = {}
    for public_id, user_id, op_type in exported:
        internal = make_id(graph_name, op_id_prefix(op_type), user_id)
        if internal not in graph_ops:
            raise ValueError(
                f"exported node '{public_id}' is not in graph '{graph_name}'"
            )
        name = f"export_{public_id}"
        out_id = make_id(graph_name, "output", name)
        graph_ops[out_id] = OutputOpEntry(
            id=out_id,
            op=OpType.OUTPUT,
            inputs=[internal],
            name=name,
            path=None,
        )
        outputs[public_id] = name
    return ParsedGraph(ops=graph_ops, inputs=lowered.inputs, seed=job_seed), outputs


def _prefix_values(entry: DocumentOp, archived: list[str]) -> list[str]:
    """A prefix export's archived strings as literal inputs this round reads.

    The runtime archives a list-mode Lambda's whole result as one JSON
    string holding the row list, and a retrieval's items as their content;
    literal columns decode each string back, so a list-mode result rides one
    JSON row per input value and other values pass through as archived.
    """
    from lumilake_server.ops.entries import LambdaOpEntry

    if isinstance(entry, LambdaOpEntry) and entry.mode in {"list", "expand", "reduce"}:
        rows: list[Any] = []
        for value in archived:
            try:
                decoded = json.loads(value)
            except ValueError:
                decoded = value
            if isinstance(decoded, list):
                rows.extend(decoded)
            else:
                rows.append(decoded)
        return [
            value if isinstance(value, str) else json.dumps(value) for value in rows
        ]
    return list(archived)


def _tail_values(rows: list[Any]) -> list[str]:
    """The settled carry rows as literal inputs a list-mode op reads."""
    return [row if isinstance(row, str) else json.dumps(row) for row in rows]


def build_convergent_tail_graph(
    plan: ConvergentPlan,
    *,
    graph_name: str,
    carried_prefix: Mapping[str, list[str]],
    carry_rows: list[dict[str, Any]],
    inputs: dict[str, list[str]],
    outputs: Sequence[Any],
    job_seed: int = 0,
) -> tuple[ParsedGraph, dict[str, list[str]]]:
    """The final tail graph, reading frozen prefix values and the exact carry."""
    from lumilake_server.parser.lowering import lower_workflow

    repeat = plan.repeat
    used_refs: set[str] = set()
    for entry in plan.tail:
        used_refs |= _entry_refs(entry)
    bound: dict[str, list[str]] = {
        key: list(values) for key, values in inputs.items() if key in used_refs
    }
    for entry in plan.prefix:
        if entry.id not in used_refs:
            continue
        if entry.id not in carried_prefix:
            raise ValueError(f"tail is missing carried prefix value '{entry.id}'")
        bound[entry.id] = _prefix_values(entry, carried_prefix[entry.id])
    bound[repeat.id] = _tail_values(carry_rows)
    graph = lower_workflow(
        list(plan.tail),
        bound,
        outputs,
        graph_name,
        job_seed=job_seed,
    )
    return graph, bound


def carry_value_from_archived(values: Sequence[str]) -> list[str]:
    """The archived carry strings preserved exactly for a later child."""
    return [value for value in values if isinstance(value, str)]


def parse_carry(
    archived: Sequence[str], until: UntilSettled, *, where: str
) -> list[dict[str, Any]]:
    """The archived export decoded to carry row objects, shape-checked."""
    rows: list[Any] = []
    for value in archived:
        if not isinstance(value, str):
            raise ValueError(f"{where}: archived value must be a string")
        try:
            decoded = json.loads(value)
        except ValueError:
            decoded = value
        if isinstance(decoded, list):
            rows.extend(decoded)
        else:
            rows.append(decoded)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(
                f"{where}: carry row {index} must be an object, got"
                f" {type(row).__name__}"
            )
    return rows


def check_carry(
    rows: Sequence[Mapping[str, Any]],
    until: UntilSettled,
    *,
    where: str,
    expected_keys: set[Any] | None = None,
) -> set[Any]:
    """Validate the carry's keys and strict-boolean flags; return its keys."""
    keys: set[Any] = set()
    for index, row in enumerate(rows):
        if until.row_key not in row:
            raise ValueError(f"{where}: carry row {index} has no '{until.row_key}'")
        key = row[until.row_key]
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            raise ValueError(
                f"{where}: carry row {index} key '{until.row_key}' must be a"
                f" string or integer, got {key!r}"
            )
        if key in keys:
            raise ValueError(f"{where}: duplicate carry key {key!r}")
        keys.add(key)
        for flag in (until.active, until.settled):
            if flag in row and not isinstance(row[flag], bool):
                raise ValueError(
                    f"{where}: carry key {key!r} '{flag}' must be a strict"
                    f" boolean, got {row[flag]!r}"
                )
    if expected_keys is not None and keys != expected_keys:
        missing = sorted(map(str, expected_keys - keys))
        extra = sorted(map(str, keys - expected_keys))
        raise ValueError(
            f"{where}: carry keys changed: missing {missing}, extra {extra}"
        )
    return keys


def pending_keys(
    rows: Sequence[Mapping[str, Any]], until: UntilSettled, *, where: str
) -> list[Any]:
    """Keys still open: active rows with no strict-true settled flag.

    Matches ``profile_prompt``: an active flag of ``False`` skips the row and a
    truthy settled flag closes it; an absent settled flag keeps an active row
    open. An empty confirmation batch or a non-empty full carry never stops.
    """
    pending: list[Any] = []
    for row in rows:
        key = row[until.row_key]
        if until.settled in row and not isinstance(row[until.settled], bool):
            raise ValueError(
                f"{where}: carry key {key!r} '{until.settled}' must be a strict"
                f" boolean, got {row[until.settled]!r}"
            )
        if row.get(until.active) is False:
            continue
        if row.get(until.settled) is True:
            continue
        pending.append(key)
    return pending
