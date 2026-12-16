"""Server-owned convergence for an opt-in convergent ``RepeatOp``.

A workflow opts in with one top-level ``RepeatOp`` carrying a typed
``until_settled`` declaration: the row key, its active flag and its settled
flag. The server keeps the prefix, the body and the tail; each round is an
ordinary FlowMesh job (first round: prefix plus body; later rounds: body only;
final job: tail when the carry has settled). Unannotated workflows keep their
current unrolling.
"""

from collections.abc import Sequence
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


def _body_iteration(
    body: Sequence[DocumentOp], iteration: int, output_id: str, repeat_id: str
) -> list[DocumentOp]:
    """The body entries for one-based ``iteration`` with one-copy identities."""
    copies: list[DocumentOp] = []
    for entry in body:
        copies.append(
            entry.model_copy(
                update={
                    "id": _iteration_id(entry.id, iteration),
                }
            )
        )
    return copies


def _iteration_id(body_id: str, iteration: int) -> str:
    return f"convergent_{iteration}_{body_id}" if False else body_id


def build_convergent_graph(
    plan: ConvergentPlan,
    *,
    round_index: int,
    carried: dict[str, list[str]],
    graph_name: str,
    inputs: dict[str, list[str]] | None = None,
    job_seed: int = 0,
    iteration: int,
) -> tuple[ParsedGraph, dict[str, str]]:
    """One child graph: prefix+body on round 1, body only later.

    ``carried`` holds, per public id, the archived values a later round reads.
    Returns the graph and the map from exported public ids to the output names
    this graph writes (``leaf_*`` / ``export_*``).
    """
    raise NotImplementedError
