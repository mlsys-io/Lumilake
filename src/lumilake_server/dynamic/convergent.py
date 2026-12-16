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
    for out in outputs:
        if out.ref in body_ids:
            raise ValueError(f"output '{out.name}' reads body id '{out.ref}'")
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
    return type(entry).model_validate(dumped)


def build_convergent_graph(
    plan: ConvergentPlan,
    repeat: RepeatOp,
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

    if iteration == 1:
        source = INPUT_REF
    else:
        source = repeat.input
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
    bound_inputs: dict[str, list[str]] = dict(inputs)
    if iteration > 1:
        assert carried_prefix is not None
        for entry in plan.prefix:
            bound_inputs[entry.id] = _prefix_values(entry, carried_prefix[entry.id])
    lowered = lower_workflow(
        [*prefix, *body],
        bound_inputs,
        [],
        graph_name,
        job_seed=job_seed,
        round_number=None,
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
