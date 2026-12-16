"""Server-owned convergence for an opt-in convergent ``RepeatOp``."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lumilake_server.ops.entries import (
    LambdaOpEntry,
    OpType,
    OutputOpEntry,
    op_id_prefix,
)
from lumilake_server.parser.common import ParsedGraph, make_id
from lumilake_server.parser.constructs import (
    INPUT_REF,
    DocumentOp,
    RepeatOp,
    UntilSettled,
)
from lumilake_server.parser.lowering import lower_workflow
from lumilake_server.parser.repeat import CopyIdentity, Scoped, iteration_copies

MAX_SETTLE_ROUNDS = 16


def convergent_payload_spec(payload: Any) -> dict[str, Any] | None:
    """The single annotated repeat entry of a YAML payload, or None."""
    if not isinstance(payload, dict) or not isinstance(payload.get("ops"), list):
        return None
    repeats = [
        e
        for e in payload["ops"]
        if isinstance(e, dict) and e.get("op") == "RepeatOp" and e.get("until_settled")
    ]
    if len(repeats) > 1:
        raise ValueError(
            "a convergent workflow takes exactly one RepeatOp with until_settled"
        )
    return repeats[0] if repeats else None


@dataclass(frozen=True)
class ConvergentPlan:
    """The validated stages of one convergent workflow."""

    repeat: RepeatOp
    prefix: tuple[DocumentOp, ...]
    tail: tuple[DocumentOp, ...]
    outputs: tuple[Any, ...]
    inputs: dict[str, list[str]]
    prefix_exports: tuple[str, ...] = ()
    seed: int = 0

    @property
    def until(self) -> UntilSettled:
        assert self.repeat.until_settled is not None
        return self.repeat.until_settled

    @property
    def repeat_id(self) -> str:
        return self.repeat.id

    @property
    def times(self) -> int:
        return self.repeat.times


class _StageScope(Scoped):
    """A stage binder: allowed ids resolve to their names; others are refused."""

    def __init__(
        self,
        ids: Mapping[str, str],
        where: str,
        names: Mapping[str, str],
        forbidden: Mapping[str, str],
        used: set[str],
    ) -> None:
        super().__init__(ids, where, {}, dict(names), None)
        self._forbidden = forbidden
        self._used = used

    def target(self, ref: Any) -> Any:
        if not isinstance(ref, str):
            return ref
        if ref in self._names:
            self._used.add(ref)
            return self._names[ref]
        if ref == INPUT_REF:
            raise ValueError(f"{self._where} may not read '{INPUT_REF}'")
        if ref in self._forbidden:
            raise ValueError(
                f"{self._where} reads '{ref}' of the {self._forbidden[ref]}"
            )
        return ref


def _lower(
    ops: Sequence[DocumentOp],
    inputs: dict[str, list[str]],
    outputs: Sequence[Any],
    scope: str,
    *,
    names: Mapping[str, str],
    forbidden: Mapping[str, str],
    job_seed: int = 0,
    copies: dict[str, CopyIdentity] | None = None,
    used: set[str] | None = None,
) -> ParsedGraph:
    resolved = dict(names)
    reads = used if used is not None else set()

    def bind(ids: Mapping[str, str], where: str, referrer: str) -> Scoped:
        return _StageScope(ids, where, resolved, forbidden, reads)

    return lower_workflow(
        ops, inputs, outputs, scope, job_seed=job_seed, copies=copies, bind=bind
    )


def _stage_names(
    inputs: Mapping[str, str], extra: Mapping[str, str] | None = None
) -> dict[str, str]:
    return {**inputs, **(extra or {})}


def validate_convergent(
    ops: Sequence[DocumentOp],
    inputs: dict[str, list[str]],
    outputs: Sequence[Any],
    seed: int = 0,
) -> ConvergentPlan | None:
    """Validate a convergent workflow before dispatch; None when unannotated."""
    repeats = [e for e in ops if isinstance(e, RepeatOp)]
    if not any(e.until_settled for e in repeats):
        return None
    if len(repeats) != 1:
        raise ValueError("a convergent workflow takes exactly one top-level RepeatOp")
    repeat = repeats[0]
    position = list(ops).index(repeat)
    prefix, tail = tuple(ops[:position]), tuple(ops[position + 1 :])
    body = tuple(repeat.body)
    body_ids = {e.id for e in body}
    prefix_ids = {e.id for e in prefix}
    tail_ids = {e.id for e in tail}
    if repeat.output not in body_ids:
        raise ValueError(
            f"RepeatOp '{repeat.id}' output '{repeat.output}' is not a body id"
        )
    if repeat.input not in prefix_ids | set(inputs):
        raise ValueError(
            f"RepeatOp '{repeat.id}' input '{repeat.input}' must be a workflow"
            " input or prefix op"
        )
    if body_ids & (prefix_ids | tail_ids):
        raise ValueError(f"RepeatOp '{repeat.id}' body id collides with an outer id")
    for name in repeat.exports:
        if name not in body_ids:
            raise ValueError(f"RepeatOp '{repeat.id}' export '{name}' is not a body id")
    input_names = {i: i for i in inputs}
    prefix_names = {**input_names, **{p: p for p in prefix_ids}}
    body_names = {
        **input_names,
        INPUT_REF: repeat.input,
        **{b: f"{repeat.id}.1.{b}" for b in body_ids},
    }
    tail_names = {
        **input_names,
        **{p: p for p in prefix_ids},
        **{t: t for t in tail_ids},
        repeat.id: repeat.id,
    }
    body_copies, _ = iteration_copies(repeat, 1, repeat.input)
    copies = {f"{repeat.id}.1.{b}": CopyIdentity(repeat.id, 1, b) for b in body_ids}
    placeholders = {**{i: ["x"] for i in inputs}, repeat.input: ["x"]}
    tail_inputs = {**placeholders, **{p: ["x"] for p in prefix_ids}, repeat.id: ["{}"]}
    _lower(
        prefix,
        inputs,
        [],
        "preflight",
        names=prefix_names,
        forbidden={**{b: "repeat body" for b in body_ids}, repeat.id: "repeat"},
        job_seed=seed,
    )
    used: set[str] = set()
    _lower(
        body_copies,
        placeholders,
        [],
        "preflight",
        names=body_names,
        forbidden={
            **{p: "prefix" for p in prefix_ids if p != repeat.input},
            **{t: "tail" for t in tail_ids},
            repeat.id: "repeat",
        },
        job_seed=seed,
        copies=copies,
        used=used,
    )
    _lower(
        tail,
        tail_inputs,
        outputs,
        repeat.id,
        names=tail_names,
        forbidden={b: "repeat body" for b in body_ids},
        job_seed=seed,
        used=used,
    )
    exports = tuple(
        entry.id for entry in prefix if entry.id in used or entry.id == repeat.input
    )
    return ConvergentPlan(
        repeat=repeat,
        prefix=prefix,
        tail=tail,
        outputs=tuple(outputs),
        inputs=inputs,
        prefix_exports=exports,
        seed=seed,
    )


def _prefix_values(entry: DocumentOp, archived: list[str]) -> list[str]:
    """Archived prefix strings as literal inputs this round reads."""
    if isinstance(entry, LambdaOpEntry) and entry.mode in {"list", "expand", "reduce"}:
        rows: list[Any] = []
        for value in archived:
            try:
                decoded = json.loads(value)
            except ValueError:
                decoded = value
            rows.extend(decoded if isinstance(decoded, list) else [decoded])
        return [v if isinstance(v, str) else json.dumps(v) for v in rows]
    return list(archived)


def _row_values(rows: Sequence[Any]) -> list[str]:
    return [row if isinstance(row, str) else json.dumps(row) for row in rows]


def _export_outputs(
    graph: ParsedGraph,
    graph_name: str,
    exported: Sequence[tuple[str, str, str]],
) -> tuple[ParsedGraph, dict[str, str]]:
    graph_ops = dict(graph.ops)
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
            id=out_id, op=OpType.OUTPUT, inputs=[internal], name=name, path=None
        )
        outputs[public_id] = name
    return ParsedGraph(ops=graph_ops, inputs=graph.inputs, seed=graph.seed), outputs


def build_convergent_graph(
    plan: ConvergentPlan,
    *,
    iteration: int,
    graph_name: str,
    carried_prefix: Mapping[str, list[str]] | None,
    carry_rows: Sequence[Mapping[str, Any]] | None,
    inputs: dict[str, list[str]],
    job_seed: int = 0,
) -> tuple[ParsedGraph, dict[str, str]]:
    """One child graph; returns the graph and public id -> export output name."""
    repeat = plan.repeat
    source = repeat.input if iteration == 1 else repeat.id
    copies, rename = iteration_copies(repeat, iteration, source)
    ops = ([*plan.prefix] if iteration == 1 else []) + copies
    prefix_ids = {e.id for e in plan.prefix}
    inputs_map = {k: list(v) for k, v in inputs.items()}
    if iteration > 1:
        if carry_rows is None or carried_prefix is None:
            raise ValueError(f"round {iteration} needs the latest carry and prefix")
        missing = [e for e in plan.prefix_exports if e not in carried_prefix]
        if missing:
            raise ValueError(f"round {iteration} missing carried prefix {missing}")
        inputs_map[repeat.id] = _row_values(carry_rows)
        for entry in plan.prefix:
            if entry.id in plan.prefix_exports:
                inputs_map[entry.id] = _prefix_values(entry, carried_prefix[entry.id])
    names = {**{i: i for i in inputs_map}, **{p: p for p in prefix_ids}, **rename}
    forbidden = {
        **{p: "prefix" for p in prefix_ids if p not in inputs_map},
        **{t.id: "tail" for t in plan.tail},
        repeat.id: "repeat",
    }
    forbidden.pop(repeat.input, None)
    graph = _lower(
        ops,
        inputs_map,
        [],
        graph_name,
        names=names,
        forbidden=forbidden,
        job_seed=job_seed,
        copies={
            rename[e.id]: CopyIdentity(repeat.id, iteration, e.id) for e in repeat.body
        },
    )
    types: dict[str, str] = {e.id: e.op for e in repeat.body}
    exported: list[tuple[str, str, str]] = []
    if iteration == 1:
        types.update({e.id: e.op for e in plan.prefix})
        exported.extend(
            (e.id, e.id, e.op) for e in plan.prefix if e.id in plan.prefix_exports
        )
    exported.append((repeat.id, rename[repeat.output], types[repeat.output]))
    return _export_outputs(graph, graph_name, exported)


def build_convergent_tail_graph(
    plan: ConvergentPlan,
    *,
    graph_name: str,
    carried_prefix: Mapping[str, list[str]],
    carry_rows: Sequence[Mapping[str, Any]],
    inputs: dict[str, list[str]],
    outputs: Sequence[Any],
    job_seed: int = 0,
) -> tuple[ParsedGraph, dict[str, list[str]]]:
    """The final tail graph reading frozen prefix values and the exact carry."""
    repeat = plan.repeat
    bound = {k: list(v) for k, v in inputs.items()}
    for entry in plan.prefix:
        if entry.id in plan.prefix_exports:
            if entry.id not in carried_prefix:
                raise ValueError(f"tail is missing carried prefix '{entry.id}'")
            bound[entry.id] = _prefix_values(entry, carried_prefix[entry.id])
    bound[repeat.id] = _row_values(carry_rows)
    names = {
        **{i: i for i in bound},
        **{e.id: e.id for e in plan.prefix},
        **{t.id: t.id for t in plan.tail},
        repeat.id: repeat.id,
    }
    graph = _lower(
        plan.tail,
        bound,
        outputs,
        graph_name,
        names=names,
        forbidden={e.id: "repeat body" for e in repeat.body},
        job_seed=job_seed,
    )
    return graph, bound


def parse_carry(
    archived: Sequence[str], until: UntilSettled, *, where: str
) -> list[dict[str, Any]]:
    """Archived export values decoded to carry row objects."""
    rows: list[Any] = []
    for value in archived:
        if not isinstance(value, str):
            raise ValueError(f"{where}: archived value must be a string")
        try:
            decoded = json.loads(value)
        except ValueError:
            decoded = value
        rows.extend(decoded if isinstance(decoded, list) else [decoded])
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
    expected_active: Mapping[Any, bool | None] | None = None,
) -> set[Any]:
    """Check carry keys, strict flags and frozen active flags; return the keys."""
    keys: set[Any] = set()
    for index, row in enumerate(rows):
        if until.row_key not in row:
            raise ValueError(f"{where}: carry row {index} has no '{until.row_key}'")
        key = row[until.row_key]
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            raise ValueError(
                f"{where}: carry key must be a string or integer, got {key!r}"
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
        if expected_active is not None and row.get(until.active) != expected_active.get(
            key
        ):
            raise ValueError(
                f"{where}: carry key {key!r} changed active flag {until.active!r}"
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
    """Keys still open: active rows without a strict-true settled flag."""
    return [
        row[until.row_key]
        for row in rows
        if row.get(until.active) is not False and row.get(until.settled) is not True
    ]
