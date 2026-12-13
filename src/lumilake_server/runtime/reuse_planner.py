"""Whole-op revision plan: which ops a reusing job keeps from the store.

A hit is a whole op whose every record the store already holds; it leaves the
graph, and its readers carry the stored values in their column-plan entries.
A miss names its cause from the newest entry the address holds.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lumilake.log import Logger
from lumilake_server.data_specs import (
    PYTHON_TASK_TYPE,
    ColumnPlanEntry,
    DataFrame,
    ListData,
    NodeRead,
    PlanKind,
    PlanRole,
    PythonData,
    PythonMode,
    parse_data_spec,
)
from lumilake_server.ops import KeyPaths, RecordKey
from lumilake_server.runtime import python_step
from lumilake_server.runtime.lambda_task_helpers import items_column
from lumilake_server.runtime.record_keys import (
    child_count_key,
    child_key,
    composite_key,
)
from lumilake_server.runtime.record_model_rows import cut_rows, merge_id, pass_id
from lumilake_server.runtime.record_store import (
    EffectVersions,
    InputMembership,
    RecordAddress,
    RecordAddressEntry,
    RecordEntry,
    RecordRealization,
    RecordSource,
    RecordStatus,
    address_object_name,
    data_spec_dict,
    digest_of,
    effect_versions,
    entry_digest,
    is_marker,
    key_text,
)
from lumilake_server.runtime.record_writer import (
    MembershipOrder,
    NodeRecords,
    RecordInput,
    RecordPlan,
    content_input,
    content_value,
    decoded,
    group_inputs,
    grouped_local_chat,
    input_nodes,
    input_values,
    join_description,
    join_indexes,
    join_inputs,
    join_row_key,
    join_row_paths,
    literal_entry,
    literal_rows,
    one_to_one,
    position_inputs,
    read_entry,
    reads_unversioned,
    realization,
    resolve_plans,
    served_declared_keys,
    split_inputs,
    typed_row_step,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp
from lumilake_server.schemas.record import DecisionState, OpDecision, RecordOutcome
from lumilake_server.utils.job_storage import ArchiveNotFound, JobStorage

_PLACEABLE_MODES = frozenset({None, PythonMode.ROW, PythonMode.PARSE})
"""A python step's modes whose rows a merge step can place back by key."""

_SERVED_TASKS = frozenset({"python", "inference", "classification", "embedding", "api"})
"""Task types whose stored value a served op carries whole; a diffusion task archives
its value as an artifact instead. A hosted model call is an ``api``
task, and a fetch is one too, but a fetch reads an unversioned URL and never
reaches this rule."""

_UPSTREAM_MISS = "upstream miss"
"""The op-level reason of a node that missed because an input did."""


def _served_entry(values: list[Any]) -> ColumnPlanEntry:
    """The slot list a partial run reads back: one entry, its own literal, so no plan
    entry clones a stage reference into a data column."""
    return ColumnPlanEntry(kind=PlanKind.LITERAL, role=PlanRole.SERVED, values=values)


def partially_servable(plan: RecordPlan) -> bool:
    """Whether an op can run on only its missed records and be merged back: a keyed one-
    to-one python step whose rows a merge step can place by key, or a keyed model op
    whose rows a merge step places in live order."""
    if not plan.keyed:
        return False
    if plan.op.task_type != PYTHON_TASK_TYPE:
        return _model_serves_rows(plan)
    spec = plan.op.data_spec
    return isinstance(spec, PythonData) and spec.mode in _PLACEABLE_MODES


def _model_serves_rows(plan: RecordPlan) -> bool:
    """Whether a keyed model op reads its rows one per record, so a partial run can cut
    those rows to the missed ones: a rowwise chat, or a list-fed model op with a literal
    row list or a node a pass-through narrows."""
    spec = plan.op.data_spec
    if isinstance(spec, DataFrame):
        return True
    if not isinstance(spec, ListData):
        return False
    return isinstance(spec.items, list) or (
        spec.node is not None and spec.items is None
    )


@dataclass(frozen=True)
class OutputShape:
    """How an output node archives its records."""

    path: str | None = None
    """The stored value's own field to archive, when the output names one."""
    whole_list: bool = False
    """An unkeyed list-mode output stores every item as its one record; a hit
    that finds a keyed record or a value that is not a list is not that shape,
    so it runs."""
    whole_run: bool = False
    """A list, reduce or expand emits one value over all its records, whatever
    records the store holds, so a hit rebuilds that one value."""

    def archived(self, values: Sequence[Any]) -> list[str]:
        selected = [_value_at_path(value, self.path) for value in values]
        if self.whole_run:
            return [_output_text(selected)]
        return [_output_text(value) for value in selected]


class RecordDecision(OpDecision):
    """What a reusing job decided for one op, and the first reason it missed."""

    node: str
    """The planned node, so a batch can attribute the decision to the members
    that own it."""


class ContentRecords(BaseModel):
    """One unversioned read this plan re-ran, as its consumers read it."""

    model_config = ConfigDict(extra="forbid")

    keyed: bool = False
    values: list[Any] = Field(default_factory=list)
    keys: list[str | None] = Field(default_factory=list)
    items: list[Any] = Field(default_factory=list)
    """One entry per item the read's task returned, as its readers take them."""

    def value_at(self, position: int) -> Any:
        return self.values[position] if self.keyed else self.values

    @property
    def lines_up(self) -> bool:
        """Whether the read hands one item per record, so its rows and the items its
        readers take stand at the same positions; one item for several records leaves
        them unkeyed."""
        return len(self.items) == len(self.values)


class GroupSlot(BaseModel):
    """One live group of a partially served reduce: its key, its live member positions,
    and the output the store holds for it, or ``None`` to compute."""

    model_config = ConfigDict(extra="forbid")

    key: str
    members: list[int] = Field(default_factory=list)
    served: Any = None
    reason: str | None = None
    """Why the store answers no output for the group, when it does not."""


class ParentSlot(BaseModel):
    """One live parent of a partially served expand: its live position, the store's
    count entry for it, and the children the store holds for it, or ``None`` to re-
    expand."""

    model_config = ConfigDict(extra="forbid")

    parent: int
    children: list[Any] | None = None
    count: RecordEntry | None = Field(default=None, exclude=True)
    """The count entry the run indexes for this parent; the step never reads it."""


class PartialRecords(BaseModel):
    """A partially served op: every live record slot, the ones the store answered, and
    the positions the dispatched op must compute."""

    model_config = ConfigDict(extra="forbid")

    keys: list[str | None] = Field(default_factory=list)
    """Every live record's key, in the order the op emits them."""
    served: list[Any] = Field(default_factory=list)
    """Each slot's stored value, or the missed marker for one it must compute."""
    missed: list[int] = Field(default_factory=list)
    """The live positions the dispatched op computes, for the plan's record count."""
    groups: list[GroupSlot] | None = None
    """A reduce's live groups in group order; ``None`` for an op of records."""
    children: list[ParentSlot] | None = None
    """An expand's live parents in parent order, each with the children the
    store holds for it, or ``None`` for a parent this run re-expands."""
    stored: list[RecordEntry] = Field(default_factory=list)
    """The entries the store answered for this op, so the run indexes them."""


class ReusePlan(BaseModel):
    """One reusing job's plan: what the store answers and every decision."""

    model_config = ConfigDict(extra="forbid")

    decisions: list[RecordDecision] = Field(default_factory=list)
    hits: dict[str, list[RecordEntry]] = Field(default_factory=dict)
    """Node id -> the trusted entries that answer its records, in key order."""
    outputs: dict[str, str] = Field(default_factory=dict)
    """Node id -> its output name, so a fully answered request rebuilds every
    hit output without the graph it planned from."""
    key_paths: dict[str, str | KeyPaths] = Field(default_factory=dict)
    """Node id -> the record-key path or paths it plans with, so a dispatched op
    keeps the key it inherited from a served input even after that input left
    the graph."""
    content: dict[str, ContentRecords] = Field(default_factory=dict)
    """Node id -> the records of an unversioned read the plan re-ran. Such a
    read never hits; its consumers name its values by value."""
    content_served: set[str] = Field(default_factory=set)
    """The re-ran reads whose every reader takes their values, so the read
    leaves the dispatched graph. A read another reader needs stays in it."""
    output_shapes: dict[str, OutputShape] = Field(default_factory=dict)
    """Node id -> how its archived output reads its stored values, for every
    output node the plan serves."""
    partial: dict[str, PartialRecords] = Field(default_factory=dict)
    """Node id -> the records a partially served op keeps and the ones it runs."""
    aliases: dict[str, str] = Field(default_factory=dict)
    """Merge step id -> the partially served op whose records it rebuilds, so a reader's
    input identity is the op's, as in a full run."""
    pass_throughs: dict[str, str] = Field(default_factory=dict)
    """Pass-through step id -> the served producer whose rows it carries, so a reader
    names that producer's records and the writer never stores the step."""
    refused: set[str] = Field(default_factory=set)
    """The ops whose stored records a reader refuses, so the plan misses them
    though the store answers them; a level leaves each to the main run."""
    held: dict[str, RecordEntry] = Field(default_factory=dict)
    """Digest -> the entry the plan read at it, for every record it kept, so the
    flush registers a held record without reading it again."""

    def served_nodes(self) -> set[str]:
        return {*self.hits, *self.content_served}


@dataclass(frozen=True)
class _Input:
    """One input's writer identity, and the record key at each of its rows."""

    named: RecordInput
    keys: Sequence[str | None]
    """The record keys a reader may take by position; blank for a read that
    hands one item for several records, whose rows carry no positional
    identity."""
    declared_node: str | None = None
    """The runtime node the op declares this input as, so a join can tell its
    first input from a literal column or a further one."""
    values: list[Any] | None = None
    """The input's records in order, when the plan holds them, so a reduce can
    group its rows before it runs."""
    plan_entry: int | None = None
    """The plan index of a literal input, so a join can tell its column apart."""
    record_keys: list[str | None] | None = None
    """The key of each record the input read, whatever its positional keys say,
    so a join names a whole-table read's rows as its writer does."""
    rows: list[Any] | None = None
    """The row list a served whole-op value holds, so a join keys its own records
    from those rows as its writer did rather than from the one whole-op record."""
    content: bool = False
    """Whether the input is a re-ran read, which names a row by the value it
    returned rather than by a stored entry."""


@dataclass(frozen=True)
class _Decision:
    """One op's outcome: a reason it misses whole, its entries when it hits, or the
    earlier records a partially served op keeps, with each record's own outcome."""

    reason: str | None = None
    entries: list[RecordEntry] | None = None
    partial: PartialRecords | None = None
    outcomes: list[RecordOutcome] = field(default_factory=list)


_NO_WRITTEN: dict[str, list[RecordEntry]] = {}
"""No entries written yet, so a plan with no phase seeds nothing."""


class ReusePlanner:
    """Decides, before dispatch, which ops of a reusing job the store answers."""

    def __init__(
        self,
        *,
        storage: JobStorage,
        logger: Logger,
        pending: Mapping[str, RecordEntry] | None = None,
    ) -> None:
        self._storage = storage
        self.logger = logger
        self._pending = {} if pending is None else pending
        """Entries this job wrote but has not committed; a later level of the same
        job serves them, and a fresh job never sees them."""

    def _probe(
        self,
        plan: RecordPlan,
        record: str | None,
        round_number: int,
        read: tuple[list[str], list[str], list[InputMembership]],
        realization: RecordRealization,
        versions: EffectVersions,
    ) -> RecordEntry | None:
        """One record's entry at the signature its inputs and spec decide."""
        input_digests, input_values, membership = read
        return self._read(
            entry_digest(
                spec_digest=plan.spec_digest,
                address=RecordAddress(
                    op=plan.op_name, record=record, round=round_number
                ),
                input_digests=input_digests,
                input_values=input_values,
                realization=realization,
                versions=versions,
                membership=membership,
            )
        )

    def _read_address(
        self, scope: str, record: str | None, round_number: int
    ) -> RecordEntry | None:
        """The newest entry the store holds at one address."""
        return read_address_entry(self._storage, scope, record, round_number)

    def _read(self, digest: str) -> RecordEntry | None:
        """One entry by digest: this job's own uncommitted write, else the store."""
        pending = self._pending.get(digest)
        return pending if pending is not None else read_entry(self._storage, digest)

    def plan(
        self,
        *,
        runtime_graph: RuntimeGraph,
        round_number: int,
        job_id: str,
        content_values: Mapping[str, NodeRecords] | None = None,
        written: dict[str, list[RecordEntry]] = _NO_WRITTEN,
    ) -> tuple[ReusePlan, RuntimeGraph]:
        """Decide every op in topological order and return the graph to dispatch."""
        decision = ReusePlan(outputs=runtime_graph.output_node_map.copy())
        missing: dict[str, str] = {}
        """Each missed node's own first reason, so what it feeds names that."""
        first_misses: dict[str, str] = {}
        """Each missed node's first missed record's own reason, which a reader of a
        partial op names as its input cause when it cannot probe per record."""
        order = runtime_graph.topological_order()
        stored: dict[str, list[RecordEntry]] = written.copy()
        plans = resolve_plans(runtime_graph, order)
        content = {} if content_values is None else content_values
        content_keys = set(content)
        for node_id in runtime_graph.topological_order(_seed_edges(runtime_graph)):
            plan = plans[node_id]
            if plan.key_path is not None:
                decision.key_paths[node_id] = plan.key_path
            if node_id in content_keys:
                self._serve_content(decision, plan, content[node_id], runtime_graph)
                continue
            if node_id in stored:
                self._serve_written(
                    decision, plan, stored[node_id], runtime_graph, missing
                )
                continue
            inputs = _planner_inputs(plan, decision, plans, content)
            expanded = self._expand_outcome(
                plan, decision, inputs, stored, round_number=round_number
            )
            if expanded is not None:
                children, missed_parents, counts = expanded
                if missed_parents:
                    missed = set(missed_parents)
                    decision.partial[node_id] = PartialRecords(
                        children=[
                            ParentSlot(
                                parent=position,
                                children=(
                                    None
                                    if position in missed
                                    else [entry.value for entry in children[position]]
                                ),
                                count=counts.get(position),
                            )
                            for position in range(len(children))
                        ],
                        stored=[entry for group in children for entry in group],
                    )
                    decision.decisions.append(
                        RecordDecision(
                            op=plan.op_name,
                            node=node_id,
                            decision=DecisionState.MISS,
                            reason="partial children",
                            records=len(missed_parents),
                        )
                    )
                    missing[node_id] = "partial children"
                    first_misses[node_id] = (
                        _first_missed_reason(decision) or "partial children"
                    )
                    continue
                answered_children = [entry for group in children for entry in group]
                decision.decisions.append(
                    RecordDecision(
                        op=plan.op_name,
                        node=node_id,
                        decision=DecisionState.HIT,
                        records=len(answered_children),
                    )
                )
                if not answered_children:
                    decision.decisions[-1] = decision.decisions[-1].model_copy(
                        update={"decision": DecisionState.MISS, "reason": "no children"}
                    )
                    missing[node_id] = "no children"
                    continue
                if not self._accept_hit(
                    decision, plan, node_id, answered_children, runtime_graph
                ):
                    missing[node_id] = decision.decisions[-1].reason or "no entry"
                    continue
                decision.hits[node_id] = answered_children
                stored[node_id] = answered_children
                continue
            grouped = self._reduce_outcome(
                plan,
                inputs,
                _reduce_rows(plan, decision, stored),
                round_number=round_number,
            )
            if grouped is not None:
                group_reason, slots, answered = grouped
                hit_groups = [slot.key for slot in slots if slot.served is not None]
                missed_groups = [slot.key for slot in slots if slot.served is None]
                if group_reason != "partial group records":
                    decision.decisions.append(
                        RecordDecision(
                            op=plan.op_name,
                            node=node_id,
                            decision=DecisionState.MISS,
                            reason=group_reason,
                            outcomes=_group_miss_outcomes(
                                plan, missing, group_reason, slots
                            ),
                        )
                    )
                    missing[node_id] = group_reason
                    first_misses[node_id] = (
                        _first_missed_reason(decision) or group_reason
                    )
                    continue
                if missed_groups:
                    decision.partial[node_id] = PartialRecords(
                        groups=slots,
                        stored=[answered[key] for key in hit_groups],
                    )
                    decision.decisions.append(
                        RecordDecision(
                            op=plan.op_name,
                            node=node_id,
                            decision=DecisionState.MISS,
                            reason=group_reason,
                            records=len(missed_groups),
                            outcomes=[
                                RecordOutcome(
                                    record=slot.key,
                                    decision=(
                                        DecisionState.HIT
                                        if slot.served is not None
                                        else DecisionState.MISS
                                    ),
                                    reason=slot.reason,
                                )
                                for slot in slots
                            ],
                        )
                    )
                    missing[node_id] = group_reason
                    first_misses[node_id] = (
                        _first_missed_reason(decision) or group_reason
                    )
                    continue
                answered_hit = [answered[key] for key in hit_groups]
                decision.decisions.append(
                    RecordDecision(
                        op=plan.op_name,
                        node=node_id,
                        decision=DecisionState.HIT,
                        records=len(answered_hit),
                        outcomes=[
                            RecordOutcome(record=slot.key, decision=DecisionState.HIT)
                            for slot in slots
                        ],
                    )
                )
                if not self._accept_hit(
                    decision, plan, node_id, answered_hit, runtime_graph
                ):
                    missing[node_id] = decision.decisions[-1].reason or "no entry"
                    continue
                decision.hits[node_id] = answered_hit
                stored[node_id] = answered_hit
                continue
            groups = _live_groups(plan, inputs) if plan.groups_keyed else None
            records = (
                _record_keys(plan, inputs)
                if groups is None
                else records_from_groups(groups)
            )
            outcome = self._decide(
                plan,
                inputs,
                records,
                round_number=round_number,
                job_id=job_id,
                missing=missing,
                decision=decision,
                stored=stored,
                runtime_graph=runtime_graph,
                node_id=node_id,
                groups=groups,
                first_misses=first_misses,
            )
            reason, hit, outcomes = outcome.reason, outcome.entries, outcome.outcomes
            if outcome.partial is not None:
                merge_step = _merge_step(plan.op.task_type, outcome.partial)
                carries = not merge_step or node_id not in runtime_graph.output_node_map
                unserved = (
                    _unserved_reader_reason(
                        runtime_graph, decision, plan.op, outcome.entries or []
                    )
                    if carries
                    else None
                )
                if unserved is not None:
                    decision.refused.add(node_id)
                refusal = unserved if merge_step else None
                if carries and refusal is None:
                    decision.partial[node_id] = outcome.partial
                decision.decisions.append(
                    RecordDecision(
                        op=plan.op_name,
                        node=node_id,
                        decision=DecisionState.MISS,
                        reason=(
                            refusal
                            or ("partial records" if carries else "value not servable")
                        ),
                        records=(
                            len(outcomes)
                            if refusal is not None
                            else len(outcome.partial.missed)
                        ),
                        outcomes=(
                            outcomes
                            if refusal is None
                            else [
                                RecordOutcome(
                                    record=row.record,
                                    decision=DecisionState.MISS,
                                    reason=refusal,
                                )
                                for row in outcomes
                            ]
                        ),
                    )
                )
                missing[node_id] = refusal or reason or "no entry"
                first_misses[node_id] = (
                    refusal or _first_missed_reason(decision) or reason or "no entry"
                )
                continue
            decision.decisions.append(
                RecordDecision(
                    op=plan.op_name,
                    node=node_id,
                    decision=(
                        DecisionState.HIT if hit is not None else DecisionState.MISS
                    ),
                    reason=reason,
                    records=(
                        len(hit) if hit is not None else _counted(plan, records, inputs)
                    ),
                    outcomes=outcomes,
                )
            )
            if hit is None:
                missing[node_id] = _miss_cause(plan, missing, reason)
                continue
            if not self._accept_hit(decision, plan, node_id, hit, runtime_graph):
                missing[node_id] = decision.decisions[-1].reason or "no entry"
                continue
            decision.hits[node_id] = hit
            stored[node_id] = hit
        _with_answered_entries(decision)
        _keep_seed_nodes_dispatched(runtime_graph, decision)
        self.logger.info(
            "Record reuse plan for job %s: %d hit op(s), %d miss op(s)",
            job_id,
            len(decision.hits),
            len(decision.decisions) - len(decision.hits),
        )
        return decision, without_hits(runtime_graph, decision)

    def _accept_hit(
        self,
        decision: ReusePlan,
        plan: RecordPlan,
        node_id: str,
        hit: Sequence[RecordEntry],
        runtime_graph: RuntimeGraph,
    ) -> bool:
        """Whether a hit may leave the graph: every reader takes the stored values and
        an output archives them; else the decision becomes a miss."""
        unserved = _unserved_reader_reason(runtime_graph, decision, plan.op, hit)
        if unserved is None and node_id in runtime_graph.output_node_map:
            shape = output_shape(plan, runtime_graph.output_paths.get(node_id))
            if shape is None or output_runs(shape, hit):
                unserved = "value not servable"
            else:
                decision.output_shapes[node_id] = shape
        if unserved is None:
            return True
        decision.refused.add(node_id)
        decision.decisions[-1] = decision.decisions[-1].model_copy(
            update={
                "decision": DecisionState.MISS,
                "reason": unserved,
                "outcomes": [
                    RecordOutcome(
                        record=outcome.record,
                        decision=DecisionState.MISS,
                        reason=unserved,
                    )
                    for outcome in decision.decisions[-1].outcomes
                ],
            }
        )
        return False

    def _serve_content(
        self,
        decision: ReusePlan,
        plan: RecordPlan,
        records: NodeRecords,
        runtime_graph: RuntimeGraph,
    ) -> None:
        """Record one unversioned read this plan re-ran."""
        keys = (
            [records.keys[position] for position in range(len(records.values))]
            if records.keyed and records.keys is not None
            else [None]
        )
        decision.decisions.append(
            RecordDecision(
                op=plan.op_name,
                node=plan.op.node_id,
                decision=DecisionState.MISS,
                reason="unversioned upstream",
                records=len(keys),
                outcomes=[
                    RecordOutcome(
                        record=key,
                        decision=DecisionState.MISS,
                        reason="unversioned upstream",
                    )
                    for key in keys
                ],
            )
        )
        decision.content[plan.op.node_id] = ContentRecords(
            keyed=records.keyed,
            values=records.values.copy(),
            keys=(
                [
                    _key_at(records.keys, position)
                    for position in range(len(records.values))
                ]
                if records.keyed
                else []
            ),
            items=records.items.copy(),
        )
        if _content_servable(runtime_graph, decision, plan.op.node_id):
            decision.content_served.add(plan.op.node_id)

    def _serve_written(
        self,
        decision: ReusePlan,
        plan: RecordPlan,
        entries: list[RecordEntry],
        runtime_graph: RuntimeGraph,
        missing: dict[str, str],
    ) -> None:
        """Record one structural step whose entries this run already wrote, so its
        readers take the writer's own addresses instead of a re-probe."""
        keys = [entry.address.record for entry in entries]
        missed = next(
            (entry for entry in entries if _entry_miss_reason(entry) is not None), None
        )
        if not entries or missed is not None:
            reason = _entry_miss_reason(missed) or "no entry"
            decision.decisions.append(
                RecordDecision(
                    op=plan.op_name,
                    node=plan.op.node_id,
                    decision=DecisionState.MISS,
                    reason=reason,
                    records=len(keys),
                    outcomes=[
                        RecordOutcome(
                            record=key, decision=DecisionState.MISS, reason=reason
                        )
                        for key in keys
                    ],
                )
            )
            missing[plan.op.node_id] = reason
            return
        decision.decisions.append(
            RecordDecision(
                op=plan.op_name,
                node=plan.op.node_id,
                decision=DecisionState.HIT,
                records=len(entries),
            )
        )
        if self._accept_hit(decision, plan, plan.op.node_id, entries, runtime_graph):
            decision.hits[plan.op.node_id] = entries
        else:
            missing[plan.op.node_id] = decision.decisions[-1].reason or "no entry"

    def _decide_children(
        self,
        plan: RecordPlan,
        parent_keys: Sequence[str],
        inputs: Sequence[_Input],
        *,
        round_number: int,
    ) -> tuple[list[list[RecordEntry]], list[int], dict[int, RecordEntry]]:
        """Each live parent's stored children, in child order, the parent positions the
        store does not answer, and each answered parent's count entry."""
        named = [item.named for item in inputs]
        served: list[list[RecordEntry]] = [[] for _ in parent_keys]
        missed: list[int] = []
        counts: dict[int, RecordEntry] = {}
        for position, parent_key in enumerate(parent_keys):
            read_digests, read_values, read_membership = position_inputs(
                named, position, keyed=True
            )
            count = self._probe(
                plan,
                child_count_key(parent_key),
                round_number,
                (read_digests, read_values, read_membership),
                RecordRealization(),
                effect_versions(plan.op),
            )
            children: list[RecordEntry] = []
            if (
                count is not None
                and _entry_miss_reason(count) is None
                and isinstance(count.value, int)
            ):
                for index in range(count.value):
                    child = self._probe(
                        plan,
                        child_key(parent_key, index),
                        round_number,
                        (read_digests, read_values, read_membership),
                        RecordRealization(),
                        effect_versions(plan.op),
                    )
                    if child is None or _entry_miss_reason(child) is not None:
                        break
                    children.append(child)
            if count is None or len(children) != count.value:
                missed.append(position)
                continue
            served[position] = children
            counts[position] = count
        return served, missed, counts

    def _expand_outcome(
        self,
        plan: RecordPlan,
        decision: ReusePlan,
        inputs: Sequence[_Input],
        stored: Mapping[str, Sequence[RecordEntry]],
        *,
        round_number: int,
    ) -> tuple[list[list[RecordEntry]], list[int], dict[int, RecordEntry]] | None:
        """An expand's ``(served children per parent, missed parents, answered counts by
        parent)``, or ``None`` when it is not an expand or its parent runs in this
        batch."""
        spec = plan.op.data_spec
        if not isinstance(spec, PythonData) or spec.mode is not PythonMode.EXPAND:
            return None
        parent_keys = _expand_parent_keys(plan, stored)
        if parent_keys is None:
            parent_keys = _content_parent_keys(plan, decision)
        if parent_keys is None:
            return None
        return self._decide_children(
            plan, parent_keys, inputs, round_number=round_number
        )

    def _reduce_outcome(
        self,
        plan: RecordPlan,
        inputs: Sequence[_Input],
        rows: Sequence[Any] | None,
        *,
        round_number: int,
    ) -> tuple[str, list[GroupSlot], dict[str, RecordEntry]] | None:
        """A reduce's ``(reason, live groups, answered entries)`` or ``None`` when it is
        not a reduce; all groups hitting serves the op, the rest dispatch it."""
        spec = plan.op.data_spec
        if not isinstance(spec, PythonData) or spec.mode is not PythonMode.REDUCE:
            return None
        if rows is None:
            # The input runs in this batch, so its rows and groups are not known
            # until it finishes.
            return "input dispatched", [], {}
        decided = self._decide_groups(plan, inputs, rows, round_number=round_number)
        if isinstance(decided, str):
            return decided, [], {}
        slots, answered = decided
        return "partial group records", slots, answered

    def _decide_groups(
        self,
        plan: RecordPlan,
        inputs: Sequence[_Input],
        rows: Sequence[Any] | None,
        *,
        round_number: int,
    ) -> tuple[list[GroupSlot], dict[str, RecordEntry]] | str:
        """A reduce's live groups in group order, each holding the output the store
        answers it with, and the entries that answered, by group key."""
        groups = _group_members(plan, rows)
        if groups is None:
            return "unkeyed row"
        slots: list[GroupSlot] = []
        entries: dict[str, RecordEntry] = {}
        versions = effect_versions(plan.op)
        for group_key, members in groups:
            input_digests, input_values, membership = _group_inputs(inputs, members)
            entry = self._probe(
                plan,
                group_key,
                round_number,
                (input_digests, input_values, membership),
                RecordRealization(),
                versions,
            )
            answered = _entry_miss_reason(entry) is None
            if answered and entry is not None:
                entries[group_key] = entry
            reason = (
                None
                if answered
                else (
                    _changed_reason(
                        self._read_address(plan.scope, group_key, round_number),
                        spec_digest=plan.spec_digest,
                        versions=versions,
                        realization=RecordRealization(),
                        input_digests=input_digests,
                        input_values=input_values,
                        membership=membership,
                    )
                    or _entry_miss_reason(entry)
                )
            )
            slots.append(
                GroupSlot(
                    key=group_key,
                    members=members,
                    served=entry.value if answered and entry is not None else None,
                    reason=reason,
                )
            )
        return slots, entries

    def _decide(
        self,
        plan: RecordPlan,
        inputs: Sequence[_Input],
        records: list[str | None] | None,
        *,
        round_number: int,
        job_id: str,
        missing: Mapping[str, str],
        decision: ReusePlan,
        stored: Mapping[str, list[RecordEntry]],
        runtime_graph: RuntimeGraph,
        node_id: str,
        groups: Mapping[str, list[int]] | None = None,
        first_misses: Mapping[str, str] | None = None,
    ) -> _Decision:
        """One op's outcome: a miss reason, its entries, or its kept records, with one
        reported outcome per record."""
        if reads_unversioned(plan.op):
            return _Decision(
                "unversioned upstream",
                outcomes=_whole_op_outcomes(records, "unversioned upstream"),
            )
        if plan.op.task_type not in _SERVED_TASKS:
            return _Decision(
                "value not servable",
                outcomes=_whole_op_outcomes(records, "value not servable"),
            )
        upstream = _upstream_cause(
            plan,
            missing,
            first_misses or {},
        )
        if upstream is not None:
            return _Decision(
                _UPSTREAM_MISS,
                outcomes=_whole_op_outcomes(records, f"{_UPSTREAM_MISS}: {upstream}"),
            )
        if _decides_its_own_records(plan):
            return _Decision(
                "records decided at run time",
                outcomes=_whole_op_outcomes(records, "records decided at run time"),
            )
        if records is None:
            return _Decision(
                "unkeyed row",
                outcomes=[
                    RecordOutcome(
                        record=None, decision=DecisionState.MISS, reason="unkeyed row"
                    )
                ],
            )
        named = [item.named for item in inputs]
        entries: list[RecordEntry] = []
        outcomes: list[RecordOutcome] = []
        source = RecordSource(job=job_id, round=round_number, task_id="")
        seeded = _seeded_records(plan, stored, runtime_graph, decision.key_paths)
        versions = effect_versions(plan.op)
        served = partially_servable(plan)
        first_reason: str | None = None
        slots: list[Any] = []
        missed: list[int] = []
        for position, record in enumerate(records):
            draw = _planned_realization(plan, records, position, source, seeded)
            if draw is None:
                return _Decision(
                    "no realization",
                    outcomes=_missed_from(
                        outcomes, records, position, "no realization"
                    ),
                )
            if plan.join_inputs:
                input_digests, input_value_digests, membership = _join_row_inputs(
                    plan, inputs, position, record, round_number
                )
            elif groups is None:
                input_digests, input_value_digests, membership = position_inputs(
                    named, position, keyed=plan.keyed
                )
            else:
                input_digests, input_value_digests, membership = _group_read(
                    inputs, groups.get(record or "")
                )
            entry = self._probe(
                plan,
                record,
                round_number,
                (input_digests, input_value_digests, membership),
                draw,
                versions,
            )
            reason = _entry_miss_reason(entry)
            found = None if reason is not None else entry
            if found is not None:
                decision.held[found.digest] = found
                entries.append(found)
                slots.append(found.value)
                outcomes.append(
                    RecordOutcome(record=record, decision=DecisionState.HIT)
                )
                continue
            cause = (
                _changed_reason(
                    self._read_address(plan.scope, record, round_number),
                    spec_digest=plan.spec_digest,
                    versions=versions,
                    realization=draw,
                    input_digests=input_digests,
                    input_values=input_value_digests,
                    membership=membership,
                )
                or reason
            )
            outcomes.append(
                RecordOutcome(record=record, decision=DecisionState.MISS, reason=cause)
            )
            if first_reason is None:
                first_reason = cause
            missed.append(position)
            slots.append(python_step.MISSED)
        if not missed:
            return _Decision(entries=entries, outcomes=outcomes)
        if len(missed) == len(records) or not served:
            # No record of this op survives, so it re-runs whole.
            return _Decision(first_reason, outcomes=outcomes)
        return _Decision(
            entries=entries,
            partial=PartialRecords(keys=list(records), served=slots, missed=missed),
            outcomes=outcomes,
        )


def _reduce_rows(
    plan: RecordPlan,
    decision: ReusePlan,
    stored: Mapping[str, Sequence[RecordEntry]],
) -> list[Any] | None:
    """The rows a reduce groups: its one keyed input's records, served or stored, in the
    order the worker zips them; a whole-op input's one stored value is its own row
    list, so those rows are grouped. ``None`` when no input is known."""
    sources = [node for node in input_nodes(plan) if node in stored]
    if sources:
        entries = stored[sources[0]]
        if len(entries) == 1 and entries[0].address.record is None:
            value = entries[0].value
            return value if isinstance(value, list) else None
        rows = [entry.value for entry in entries]
        return rows if rows else None
    # A reduce whose input runs in this batch groups that input's own rows, which its
    # spec read names; those group keys are not known until that input finishes.
    return None


def _expand_parent_keys(
    plan: RecordPlan,
    stored: Mapping[str, Sequence[RecordEntry]],
) -> list[str] | None:
    """A live parent key per row an expand reads, from its served parent's keys;
    ``None`` when that parent runs in this batch, whole or in part, since a parent this
    run computes has no recorded identity to probe its children at."""
    sources = [node for node in input_nodes(plan) if node in stored]
    if not sources:
        return None
    source = sources[0]
    keys = [entry.address.record for entry in stored[source]]
    if not keys or any(key is None for key in keys):
        return None
    return [str(key) for key in keys]


def _content_parent_keys(plan: RecordPlan, decision: ReusePlan) -> list[str] | None:
    """A live parent key per row an expand reads, from an unversioned read the plan re-
    ran and its rows read keyed; ``None`` when that read is not its one keyed input."""
    keyed = [
        node
        for node in input_nodes(plan)
        if node in decision.content and decision.content[node].keyed
    ]
    if len(keyed) != 1 or not decision.content[keyed[0]].lines_up:
        return None
    keys = decision.content[keyed[0]].keys
    if not keys or any(key is None for key in keys):
        return None
    return [str(key) for key in keys]


def _with_answered_entries(decision: ReusePlan) -> None:
    """Add every entry a hit or a partially served op answered to ``held``, so the flush
    registers the children and groups its partial op keeps."""
    for entries in decision.hits.values():
        for entry in entries:
            decision.held[entry.digest] = entry
    for partial in decision.partial.values():
        for entry in partial.stored:
            decision.held[entry.digest] = entry


def rebuilt_output(plan: ReusePlan, node_id: str) -> list[str]:
    """A hit output's archived values, shaped the way its output node emits them."""
    entries = plan.hits[node_id]
    shape = plan.output_shapes.get(node_id, OutputShape())
    if entries[0].address.record is not None:
        return shape.archived([entry.value for entry in entries])
    value = entries[0].value
    if not isinstance(value, list):
        return shape.archived([value])
    return shape.archived(value)


def _output_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def records_from_entries(
    entries: Sequence[RecordEntry], paths: str | KeyPaths | None
) -> NodeRecords:
    """Entries as the writer reads a finished node: values, keys and their digests."""
    records = NodeRecords(
        keyed=entries[0].address.record is not None,
        values=hit_values(entries),
        keys=[entry.address.record for entry in entries],
        paths=paths,
        entries=list(entries),
    )
    for entry in entries:
        records.digests[entry.address.record, entry.address.round] = (
            entry.digest,
            entry.value_digest,
        )
    return records


def served_records(plan: ReusePlan) -> dict[str, NodeRecords]:
    """The records every hit serves, shaped as the writer reads a finished node, plus
    the groups a partial reduce and the children and child counts a partial expand
    already holds, so the run indexes them."""
    served: dict[str, NodeRecords] = {}
    for node_id, entries in plan.hits.items():
        served[node_id] = records_from_entries(entries, plan.key_paths.get(node_id))
    for node_id, partial in plan.partial.items():
        entries = partial.stored.copy()
        if partial.children is not None:
            entries = [
                slot.count for slot in partial.children if slot.count is not None
            ] + entries
        if not entries:
            continue
        records = NodeRecords(
            keyed=True,
            values=[entry.value for entry in entries],
            keys=[entry.address.record for entry in entries],
            entries=entries,
        )
        served[node_id] = records
    return served


def writer_records(
    plan: ReusePlan, content_values: Mapping[str, NodeRecords]
) -> dict[str, NodeRecords]:
    """The records a reusing job hands its writer: re-ran reads and every hit."""
    return {**content_values, **served_records(plan)}


_PROMPT_TASKS = frozenset({"inference"})
"""Task types whose output items carry the per-row prompt a history rebuilds
from; a stored value holds the output text alone."""


def output_shape(plan: RecordPlan, path: str | None) -> OutputShape | None:
    """How a hit output archives its records; ``None`` if no stored value holds it."""
    if plan.op.task_type in _PROMPT_TASKS:
        return None
    if path == "items":
        # An ``items`` output archives each whole item, envelope and all, which no
        # stored value holds.
        return None
    spec = plan.op.data_spec
    whole_list = (
        isinstance(spec, PythonData) and spec.mode is PythonMode.LIST and not plan.keyed
    )
    whole_run = (
        isinstance(spec, PythonData) and spec.mode in python_step.WHOLE_RESULT_MODES
    )
    if path is None or path == "":
        return OutputShape(whole_list=whole_list, whole_run=whole_run)
    field = _stored_path(path)
    if field is None:
        return None
    return OutputShape(path=field, whole_list=whole_list, whole_run=whole_run)


def output_runs(shape: OutputShape, entries: Sequence[RecordEntry]) -> bool:
    """Whether a hit output runs: it reads a field or list no stored value holds."""
    if shape.whole_list:
        return entries[0].address.record is not None or not isinstance(
            entries[0].value, list
        )
    return any(
        _value_at_path(value, shape.path) is _UNSET for value in hit_values(entries)
    )


def _merge_step(task_type: str, partial: PartialRecords) -> bool:
    """Whether a merge step rebuilds a partially served op."""
    return (
        partial.groups is None
        and partial.children is None
        and task_type != PYTHON_TASK_TYPE
    )


def _rewritten(
    op: RuntimeOp, plan: ReusePlan, runtime_graph: RuntimeGraph
) -> RuntimeOp:
    """An op reading its served inputs' values, each entry gaining values; a partially
    served op keeps every column at its live width and gains a slot list that tells its
    step which records it computes."""
    partial = plan.partial.get(op.node_id)
    if partial is not None:
        if op.task_type != PYTHON_TASK_TYPE:
            return _narrowed_model(op, partial)
        return _rewritten_slots(op, partial, plan, runtime_graph)
    served = [node for node in op.dependencies if _served_node(plan, node)]
    if not served:
        return op
    if op.task_type != PYTHON_TASK_TYPE:
        # A model op reads its served producer's rows through a pass-through step, which
        # carries them, so its spec, and its digest, stay a full run's and its address
        # is the one a full run stores.
        return op
    spec = op.data_spec
    if isinstance(spec, PythonData) and spec.plan:
        rewritten = _rewritten_plan(op, spec, plan, runtime_graph)
        return op.model_copy(update={"data_spec": rewritten})
    raise ValueError(f"op '{op.node_id}' cannot read a served record")


def _rewritten_plan(
    op: RuntimeOp,
    spec: PythonData,
    plan: ReusePlan,
    runtime_graph: RuntimeGraph,
) -> PythonData:
    """A python step whose plan entries read the values of served inputs."""
    rewritten: list[ColumnPlanEntry] = []
    for entry in spec.plan:
        node = entry.node
        if node is None or not _served_node(plan, node):
            rewritten.append(entry)
            continue
        column = _plan_column(plan, node, entry, runtime_graph)
        if column is None:
            raise ValueError(f"op '{op.node_id}' cannot rebuild a served column")
        rewritten.append(entry.model_copy(update={"values": column}))
    return spec.model_copy(update={"plan": rewritten})


def _rewritten_slots(
    op: RuntimeOp,
    partial: PartialRecords,
    plan: ReusePlan,
    runtime_graph: RuntimeGraph,
) -> RuntimeOp:
    """A partially served op as its step reads it: every column keeps its live width, so
    a literal or served column names each record by the position the writer keys it at,
    and the slot list tells the step what it computes and in what order to emit it."""
    spec = op.data_spec
    if not isinstance(spec, PythonData) or not spec.plan:
        raise ValueError(f"op '{op.node_id}' cannot rewrite a partial run")
    rewritten = _rewritten_plan(op, spec, plan, runtime_graph)
    slots = _partial_slots(partial)
    return op.model_copy(
        update={
            "data_spec": rewritten.model_copy(update={"plan": [*rewritten.plan, slots]})
        }
    )


def _partial_slots(partial: PartialRecords) -> ColumnPlanEntry:
    """The served slot entry for a partial op: one per group or child, else one record
    per live position."""
    if partial.groups is not None:
        return _served_entry(
            [slot.model_dump(exclude_none=True) for slot in partial.groups]
        )
    if partial.children is not None:
        return _served_entry(
            [slot.model_dump(exclude_none=True) for slot in partial.children]
        )
    return _served_entry(
        [[key, value] for key, value in zip(partial.keys, partial.served)]
    )


def _narrowed_model(op: RuntimeOp, partial: PartialRecords) -> RuntimeOp:
    """A partially served model op reading only its missed rows: each literal rows list
    is cut to the missed positions, so it reads exactly the rows this run computes."""
    spec = cut_rows(data_spec_dict(op), partial.missed)
    return op.model_copy(update={"data_spec": parse_data_spec(op.task_type, spec)})


def _list_refs(value: Any) -> list[Mapping[str, Any]] | None:
    """Every node reference a data spec makes, or ``None`` when one carries an
    expression, which no stored value can fill in place."""
    refs: list[Mapping[str, Any]] = []

    def walk(item: Any) -> bool:
        if isinstance(item, Mapping):
            node = item.get("node")
            if isinstance(node, str) and "path" in item:
                if item.get("expr") is not None:
                    return False
                refs.append(item)
                return True
            return all(walk(nested) for nested in item.values())
        if isinstance(item, list):
            return all(walk(nested) for nested in item)
        return True

    return refs if walk(value) else None


_OUTPUT_ENVELOPES = ("value.items.output", "items.output")
_VALUE_ENVELOPES = ("value.items.value", "items.value")
_ENVELOPES = (*_OUTPUT_ENVELOPES, *_VALUE_ENVELOPES)


def _model_entry_values(
    entries: Sequence[RecordEntry], path: Any, typed: bool
) -> list[Any]:
    """Every value a model op reads from a hit at ``path``, in record order."""
    field = _stored_path(path)
    if field is None:
        return [_UNSET]
    values = [
        _value_at_path(value, field, decode=False) for value in hit_values(entries)
    ]
    whole_output = typed and field == "" and path in _OUTPUT_ENVELOPES
    if not whole_output:
        return values
    return [_UNSET if v is _UNSET else _output_text(v) for v in values]


def _stored_path(path: Any) -> str | None:
    """The field an envelope path selects inside a stored value, or ``None``."""
    if not isinstance(path, str) or not path:
        return None
    for prefix in _ENVELOPES:
        if path == prefix:
            return ""
        if path.startswith(prefix + "."):
            return path[len(prefix) + 1 :]
    return None


def _served_node(plan: ReusePlan, node: Any) -> bool:
    """Whether one of the plan's served nodes answers ``node``."""
    return isinstance(node, str) and (node in plan.hits or node in plan.content_served)


def _content_servable(
    runtime_graph: RuntimeGraph, plan: ReusePlan, node_id: str
) -> bool:
    """Whether every reader of a re-ran read takes its values."""
    readers = [
        reader
        for reader in runtime_graph.nodes.values()
        if node_id in reader.dependencies
    ]
    if not readers:
        return True
    return all(_reader_takes_content(plan, node_id, reader) for reader in readers)


def _reader_takes_content(plan: ReusePlan, node_id: str, reader: RuntimeOp) -> bool:
    """Whether one reader can read a re-ran read's values in place of its node."""
    if reader.task_type != PYTHON_TASK_TYPE:
        return False
    spec = reader.data_spec
    if not isinstance(spec, PythonData):
        return False
    if not spec.plan:
        return False
    for entry in spec.plan:
        if entry.node != node_id:
            continue
        column = _content_column(plan, node_id, entry)
        if not column or any(value is _UNSET for value in column):
            return False
    return True


def _content_column(
    plan: ReusePlan, node: str, entry: ColumnPlanEntry
) -> list[Any] | None:
    """The column a python reader takes from a re-ran read: its items, which a full
    run's task hands it one cell per, not one cell per stored record."""
    content = plan.content[node]
    try:
        return items_column(
            entry.model_dump(exclude_none=True, exclude={"values"}),
            content.items,
            _as_is,
            "served",
        )
    except ValueError:
        return None


def hit_values(entries: Sequence[RecordEntry]) -> list[Any]:
    """Every stored value one hit answers with, one per record or per item."""
    if entries[0].address.record is not None:
        return [entry.value for entry in entries]
    value = entries[0].value
    return value if isinstance(value, list) else [value]


_WRAPPED_TASKS = frozenset({"python", "inference"})
"""Task types whose items carry their value under ``output``, which the writer
stores unwrapped."""


class ItemWrapping(StrEnum):
    """How a producer's item carries its value: a row step's ``text`` beside the bare
    ``output``, or the bare item alone."""

    OUTPUT = "output"
    TEXT = "text"


def _wrap(op: RuntimeOp) -> ItemWrapping | None:
    """``text`` for a row step's item, ``output`` for a bare item, else ``None``."""
    if typed_row_step(op):
        return ItemWrapping.TEXT
    return ItemWrapping.OUTPUT if op.task_type in _WRAPPED_TASKS else None


def _plan_column(
    plan: ReusePlan,
    node: str,
    entry: ColumnPlanEntry,
    runtime_graph: RuntimeGraph,
) -> list[Any] | None:
    """An answered input's column for a python step, built as the worker builds it."""
    if node in plan.content:
        return _content_column(plan, node, entry)
    producer = runtime_graph.nodes[node]
    return served_column(
        plan.hits[node],
        entry,
        _wrap(producer),
        grouped_local_chat(producer),
    )


def served_lists(entries: Sequence[RecordEntry], grouped: bool) -> list[list[Any]]:
    """A hit producer's item outputs: one list per keyed row, one whole-op value, or
    every keyed row folded into the one grouped list a local chat emits."""
    if entries[0].address.record is None:
        return [[output] for output in entries[0].value]
    if grouped:
        return [[[entry.value for entry in entries]]]
    return [[entry.value] for entry in entries]


def served_column(
    entries: Sequence[RecordEntry],
    entry: ColumnPlanEntry,
    wrapping: ItemWrapping | None,
    grouped: bool,
) -> list[Any] | None:
    """The column a python step reads from a hit producer, built as its item shape."""
    if entry.grouped:
        return None
    items: list[Any] = []
    for values in served_lists(entries, grouped):
        for item in values:
            if wrapping is ItemWrapping.TEXT:
                items.append({"output": _output_text(item), "value": item})
            elif wrapping is ItemWrapping.OUTPUT:
                items.append({"output": item})
            else:
                items.append(item)
    try:
        return items_column(
            entry.model_dump(exclude_none=True, exclude={"values"}),
            items,
            _as_is,
            "served",
        )
    except ValueError:
        return None


def _as_is(value: Any) -> Any:
    return value


def _key_at(keys: Sequence[str | None] | None, position: int) -> str | None:
    """The key of the record at ``position``, or ``None`` when it has none."""
    if keys is None or position >= len(keys):
        return None
    return keys[position]


_UNSET = object()


def _value_at_path(value: Any, path: Any, decode: bool = True) -> Any:
    """One stored value selected at ``path``, or ``_UNSET`` when a part is missing."""
    if not isinstance(path, str) or not path:
        return value
    current = value
    for part in path.split("."):
        if isinstance(current, str):
            if not decode:
                return _UNSET
            try:
                current = json.loads(current)
            except ValueError:
                return _UNSET
        if not isinstance(current, dict) or part not in current:
            return _UNSET
        current = current[part]
    return current


def _keep_seed_nodes_dispatched(runtime_graph: RuntimeGraph, plan: ReusePlan) -> None:
    """Demote a seed node a dispatched reader still reads, so the graph holds it."""
    placed = {d.node: index for index, d in enumerate(plan.decisions)}
    readers = _dispatched_seed_readers(runtime_graph, plan)
    for node_id, reader in readers.items():
        name = runtime_graph.op_names.get(reader, reader)
        decision = plan.decisions[placed[node_id]]
        reason = f"read by dispatched '{name}'"
        update = {
            "decision": DecisionState.MISS,
            "reason": reason,
            "outcomes": [
                RecordOutcome(
                    record=outcome.record, decision=DecisionState.MISS, reason=reason
                )
                for outcome in decision.outcomes
            ],
        }
        plan.decisions[placed[node_id]] = decision.model_copy(update=update)
        del plan.hits[node_id]


def _dispatched_seed_readers(
    runtime_graph: RuntimeGraph, plan: ReusePlan
) -> dict[str, str]:
    """Each hit seed node read by a dispatched op, mapped to that reader's id."""
    readers: dict[str, str] = {}
    for reader in runtime_graph.nodes.values():
        if reader.node_id in plan.hits:
            continue
        spec = reader.data_spec
        if isinstance(spec, DataFrame) and isinstance(spec.seeds, NodeRead):
            readers.setdefault(spec.seeds.node, reader.node_id)
    return {node_id: readers[node_id] for node_id in plan.hits if node_id in readers}


def without_hits(runtime_graph: RuntimeGraph, plan: ReusePlan) -> RuntimeGraph:
    """The graph to dispatch, with every served node reading its value instead and every
    partial op carrying the slots its run has to fill."""
    nodes: dict[str, RuntimeOp] = {}
    for node_id in runtime_graph.node_order:
        if node_id in plan.served_nodes():
            continue
        nodes[node_id] = _rewritten(runtime_graph.nodes[node_id], plan, runtime_graph)
    record_keys = _dispatch_record_keys(runtime_graph, plan, nodes)
    output_node_map = runtime_graph.output_node_map.copy()
    before, after = _plumbing_nodes(plan, nodes, output_node_map, runtime_graph)
    op_names = runtime_graph.op_names.copy()
    for node_id in runtime_graph.node_order:
        if node_id not in nodes:
            continue
        for step_id in before.get(node_id, ()):
            source = plan.pass_throughs[step_id]
            op_names[step_id] = runtime_graph.op_names.get(source, source)
        for merge in after.get(node_id, ()):
            op_names[merge] = runtime_graph.op_names.get(node_id, node_id)
    order: list[str] = []
    for node_id in runtime_graph.node_order:
        if node_id not in nodes:
            continue
        order.extend(node for node in before.get(node_id, ()) if node in nodes)
        order.append(node_id)
        order.extend(node for node in after.get(node_id, ()) if node in nodes)
    return RuntimeGraph(
        nodes=nodes,
        node_order=order,
        output_node_map={
            node_id: name
            for node_id, name in output_node_map.items()
            if node_id in nodes
        },
        output_paths={
            node_id: path
            for node_id, path in runtime_graph.output_paths.items()
            if node_id in nodes
        },
        dsl_to_runtime=runtime_graph.dsl_to_runtime.copy(),
        record_keys=record_keys,
        op_names=op_names,
    )


def _plumbing_nodes(
    plan: ReusePlan,
    nodes: dict[str, RuntimeOp],
    output_node_map: dict[str, str],
    runtime_graph: RuntimeGraph,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Each partial model op's pass-through steps to place before it and its merge step
    to place after it, rewiring readers and the output mapping."""
    before: dict[str, list[str]] = {}
    after: dict[str, list[str]] = {}
    for node_id, partial in plan.partial.items():
        op = nodes.get(node_id)
        if op is None or not _merge_step(op.task_type, partial):
            continue
        rewired = op
        for source in [node for node in op.dependencies if node in plan.hits]:
            step_id = _pass_through(
                nodes, plan, runtime_graph, node_id, source, partial
            )
            before.setdefault(node_id, []).append(step_id)
            rewired = _reference(source, step_id, rewired)
        nodes[node_id] = rewired
        merge = merge_id(node_id)
        nodes[merge] = _merge_op(merge, node_id, partial)
        after.setdefault(node_id, []).append(merge)
        plan.aliases[merge] = node_id
        _point_readers_at(nodes, node_id, merge)
        if node_id in output_node_map:
            output_node_map[merge] = output_node_map.pop(node_id)
    for node_id in [node for node in nodes if node not in plan.partial]:
        op = nodes[node_id]
        if op.task_type == PYTHON_TASK_TYPE:
            continue
        for source in [node for node in op.dependencies if node in plan.hits]:
            step_id = _pass_through(nodes, plan, runtime_graph, node_id, source, None)
            before.setdefault(node_id, []).append(step_id)
            nodes[node_id] = _reference(source, step_id, nodes[node_id])
    return before, after


def _pass_through(
    nodes: dict[str, RuntimeOp],
    plan: ReusePlan,
    runtime_graph: RuntimeGraph,
    node_id: str,
    source: str,
    partial: PartialRecords | None,
) -> str:
    """The pass-through step ``node_id`` reads ``source`` through: every served row for
    an op that computes all of them, or the rows its partial run reads."""
    rows = _served_rows(plan, runtime_graph.nodes[source])
    positions = None
    if rows is not None:
        positions = (
            list(range(len(rows))) if partial is None else _positions(rows, partial)
        )
    if rows is None or positions is None:
        raise ValueError(f"op '{node_id}' cannot read a served row list")
    step_id = pass_id(node_id, source)
    nodes[step_id] = _pass_op(step_id, positions, rows)
    plan.pass_throughs[step_id] = source
    return step_id


def _point_readers_at(nodes: dict[str, RuntimeOp], node_id: str, merge: str) -> None:
    """Every dispatched reader of ``node_id`` reads the merge step instead: its
    dependency edge and the references its data spec names, so it takes every live row
    rather than the computed ones alone."""
    for reader_id, reader in list(nodes.items()):
        if reader_id in (merge, node_id) or node_id not in reader.dependencies:
            continue
        spec = data_spec_dict(reader)
        _rename_refs(spec, node_id, merge)
        nodes[reader_id] = reader.model_copy(
            update={
                "data_spec": parse_data_spec(reader.task_type, spec),
                "dependencies": tuple(
                    merge if node == node_id else node for node in reader.dependencies
                ),
            }
        )


def _merge_op(merge: str, node_id: str, partial: PartialRecords) -> RuntimeOp:
    """The merge step: a slot list of every live row's stored value, and the partial
    run's computed rows flattened back to one per row."""
    slots = [
        {"key": key, "value": value} for key, value in zip(partial.keys, partial.served)
    ]
    return _plumbing_op(
        merge,
        PythonData(
            mode=PythonMode.MERGE,
            plan=[
                ColumnPlanEntry(kind=PlanKind.LITERAL, values=slots),
                ColumnPlanEntry(kind=PlanKind.STAGE, node=node_id, flatten=True),
            ],
            timeout_s=python_step.DEFAULT_TIMEOUT_SECONDS,
        ),
        dependencies=(node_id,),
    )


def _pass_op(
    step_id: str,
    positions: Sequence[int],
    rows: list[Mapping[str, Any]],
) -> RuntimeOp:
    """The pass-through step: the served producer's rows at ``positions``, in live
    order, as literals, since the store served that producer and no task emitted
    them."""
    return _plumbing_op(
        step_id,
        PythonData(
            mode=PythonMode.PASS_THROUGH,
            plan=[
                ColumnPlanEntry(kind=PlanKind.LITERAL, values=rows),
                ColumnPlanEntry(kind=PlanKind.LITERAL, values=list(positions)),
            ],
            timeout_s=python_step.DEFAULT_TIMEOUT_SECONDS,
        ),
        dependencies=(),
    )


def _served_rows(plan: ReusePlan, source: RuntimeOp) -> list[Mapping[str, Any]] | None:
    """A served producer's whole item list, each row rebuilt the way its own step emits
    it, or ``None`` when the store holds no entry for it."""
    entries = plan.hits.get(source.node_id)
    if not entries:
        return None
    bare = source.task_type == PYTHON_TASK_TYPE and not typed_row_step(source)
    wrapped = _wrap(source)
    return [
        _served_item(item, None if bare else wrapped)
        for entries_of_row in served_lists(entries, grouped_local_chat(source))
        for item in entries_of_row
    ]


def _positions(
    rows: Sequence[Mapping[str, Any]], partial: PartialRecords
) -> list[int] | None:
    """The producer rows a partial op reads: its missed positions when the column
    carries one value per live record, the single row a broadcasting column repeats over
    every row this run computes, or ``None`` when the column's rows match neither the
    live records nor one value."""
    missed = list(partial.missed)
    if len(rows) == len(partial.keys):
        return missed
    if len(rows) == 1:
        return [0] * len(missed)
    return None


def _served_item(value: Any, wrapped: ItemWrapping | None) -> Mapping[str, Any]:
    """One stored value as the item its producer's step emitted."""
    if wrapped is ItemWrapping.TEXT:
        return {"output": _output_text(value), "value": value}
    if wrapped is ItemWrapping.OUTPUT:
        return {"output": _output_text(value)}
    return {"output": value}


def _plumbing_op(
    node_id: str,
    spec: PythonData,
    *,
    dependencies: tuple[str, ...],
) -> RuntimeOp:
    """A generated python step a partial run inserts to carry rows between the op it
    narrows and its readers."""
    return RuntimeOp(
        node_id=node_id,
        task_type=PYTHON_TASK_TYPE,
        backend=python_step.BACKEND,
        model="",
        data_spec=spec,
        model_spec={},
        inference_spec={},
        dependencies=dependencies,
    )


def _reference(source: str, step_id: str, op: RuntimeOp) -> RuntimeOp:
    """The op reading ``step_id`` where it named ``source``, its dependency edge and
    paths rewritten so the step's items, which are the producer's own, read as they
    did."""
    spec = data_spec_dict(op)
    _rename_refs(spec, source, step_id)
    return op.model_copy(
        update={
            "data_spec": parse_data_spec(op.task_type, spec),
            "dependencies": tuple(
                step_id if node == source else node for node in op.dependencies
            ),
        }
    )


def _rename_refs(value: Any, old: str, new: str) -> None:
    if isinstance(value, dict):
        if value.get("node") == old:
            value["node"] = new
        for item in value.values():
            _rename_refs(item, old, new)
    elif isinstance(value, list):
        for item in value:
            _rename_refs(item, old, new)


def _dispatch_record_keys(
    runtime_graph: RuntimeGraph, plan: ReusePlan, nodes: Mapping[str, RuntimeOp]
) -> dict[str, RecordKey]:
    """Each dispatched op's declared key, plus one inherited from a served input."""
    keys = {
        node_id: key
        for node_id, key in runtime_graph.record_keys.items()
        if node_id in nodes
    }
    # Only a served input declares a key: a dispatched producer hands its rows' keys
    # down by position, as a full run does, whatever path its op declares.
    for node_id, op in nodes.items():
        path = plan.key_paths.get(node_id)
        if node_id in keys or path is None:
            continue
        sources = [
            node
            for node in op.dependencies
            if node not in nodes and plan.key_paths.get(node)
        ]
        if len(sources) == 1:
            keys[node_id] = RecordKey(node=sources[0], path=path)
    return keys


def _partial_input_keys(
    plan: RecordPlan, decision: ReusePlan, node: str, name: str
) -> _Input:
    """A partly served input as a keyed reader reads it: every kept record's key at
    its position, so the reader decides each record on its own."""
    partial = decision.partial[node]
    keys = [key for key in partial.keys if key is not None]
    return _Input(
        named=RecordInput(keyed=True, records=[], node=name, keys=keys),
        keys=keys,
        declared_node=node,
    )


def _planner_inputs(
    plan: RecordPlan,
    decision: ReusePlan,
    plans: Mapping[str, RecordPlan],
    content: Mapping[str, NodeRecords],
) -> list[_Input]:
    """The inputs one op's records read, named the way the writer names them."""
    inputs: list[_Input] = []
    declared = plan.declared
    for node in input_nodes(plan):
        name = plan.logical_names.get(node, node)
        hit = decision.hits.get(node)
        if hit is not None:
            inputs.append(
                _served_input(
                    hit, name, node, _reader_key(plan, declared), decision.key_paths
                )
            )
            continue
        if node in decision.content:
            inputs.append(_content_input(decision.content[node], name, node))
            continue
        partial = decision.partial.get(node)
        if partial is not None:
            inputs.append(_partial_input_keys(plan, decision, node, name))
            continue
        values = input_values(plan.op, node)
        inputs.append(
            _Input(
                named=RecordInput(
                    keyed=False,
                    records=[
                        (digest_of({"node": node, "values": values}), digest_of(values))
                    ],
                ),
                keys=[None],
                declared_node=node,
            )
        )
    for index, rows in enumerate(literal_rows(plan)):
        entry = literal_entry(plan, index)
        if plan.key_paths:
            inputs.append(_join_literal_input(rows, plan.key_paths, entry))
            continue
        inputs.append(_literal_input(rows, plan.key_path))
    return inputs


def _join_literal_input(
    rows: Sequence[Any], key_paths: list[str], plan_entry: int | None
) -> _Input:
    """A join's literal rows, each named by its own key as the writer names it: one
    record per row, digests over the single row a key selects."""
    keys = [composite_key(row, key_paths) for row in rows]
    return _Input(
        named=RecordInput(
            keyed=True,
            records=[(digest_of({"values": [row]}), digest_of(row)) for row in rows],
            keys=keys,
        ),
        keys=keys,
        values=list(rows),
        plan_entry=plan_entry,
    )


def _decides_its_own_records(plan: RecordPlan) -> bool:
    """Whether a keyed reader that is not one-to-one, declaring its key on a served
    input, decides its records as it runs: a list op emits a count its input rows do not
    fix, so the store cannot say what they are without running it."""
    declared = plan.declared
    return (
        not one_to_one(plan.op)
        and plan.keyed
        and declared is not None
        and declared.node != plan.op.node_id
    )


def _reader_key(plan: RecordPlan, declared: RecordKey | None) -> RecordKey | None:
    """The key a reader's records take from its declared input, as the writer applies
    it: a 1:1 reader reads another path than its own output's, a non-1:1 reader keys its
    own rows and takes nothing from the input."""
    return declared if one_to_one(plan.op) else None


def _served_input(
    records: Sequence[RecordEntry],
    name: str,
    node: str,
    key: RecordKey | None,
    key_paths: Mapping[str, str | KeyPaths],
) -> _Input:
    """A served input, named by the entry each record read, its rows keyed at the path
    the reader declares on it: the keys its writer tested each row under, whatever path
    the entry's own address carries."""
    own = [entry.address.record for entry in records]
    keys: Sequence[str | None] = own
    if key is not None and key.node == node:
        keys = served_declared_keys(
            key.path, key_paths.get(node), own, [entry.value for entry in records]
        )
    keyed = records[0].address.record is not None
    return _Input(
        named=RecordInput(
            keyed=keyed,
            records=[(entry.digest, entry.value_digest or "") for entry in records],
            node=name,
            keys=own,
        ),
        keys=keys,
        declared_node=node,
        values=[entry.value for entry in records],
        record_keys=own,
        rows=(
            None
            if keyed or not isinstance(records[0].value, list)
            else records[0].value
        ),
    )


def _group_members(
    plan: RecordPlan, rows: Sequence[Any] | None
) -> list[tuple[str, list[int]]] | None:
    """A reduce's groups as ``(by value, member positions)`` in first-appearance order,
    from the rows it groups; ``None`` when those rows are not known before the op runs,
    so the group is a whole-op miss."""
    spec = plan.op.data_spec
    if not isinstance(spec, PythonData) or not spec.by or rows is None:
        return None
    groups: dict[str, list[int]] = {}
    for position, row in enumerate(rows):
        found = _value_at_path(decoded(row), spec.by)
        if found is _UNSET:
            return None
        groups.setdefault(key_text(found), []).append(position)
    return list(groups.items())


def _group_inputs(
    inputs: Sequence[_Input], members: Sequence[int]
) -> tuple[list[str], list[str], list[InputMembership]]:
    """What one reduce group read, named in the order the writer names it: each keyed
    input's record at each member, then every whole input once."""
    keyed, whole = split_inputs([item.named for item in inputs])
    digests: list[str] = []
    values: list[str] = []
    read = MembershipOrder()
    for member in members:
        read_digests, read_values, member_membership = position_inputs(
            keyed, member, keyed=True
        )
        digests.extend(read_digests)
        values.extend(read_values)
        read.extend(member_membership)
    whole_digests, whole_values, whole_membership = position_inputs(
        whole, 0, keyed=False
    )
    digests.extend(whole_digests)
    values.extend(whole_values)
    read.extend(whole_membership)
    return digests, values, read.groups()


def _content_input(
    records: ContentRecords, node: str, declared: str | None = None
) -> _Input:
    """An unversioned read the plan re-ran, named by the writer's own rule: each row by
    the value the read returned, so the two sides share one identity."""
    named = content_input(
        NodeRecords(keyed=records.keyed, values=records.values, keys=records.keys)
    )
    positions = range(len(records.values)) if records.keyed else range(1)
    contents = [content_value(records.value_at(position)) for position in positions]
    record_keys: list[str | None] = (
        [records.keys[position] for position in positions] if records.keyed else [None]
    )
    keys: list[str | None] = (
        record_keys if records.lines_up else [None] * len(record_keys)
    )
    return _Input(
        named=RecordInput(
            keyed=named.keyed, records=named.records, node=node, keys=keys
        ),
        keys=keys,
        declared_node=declared,
        values=contents if records.keyed else None,
        record_keys=record_keys,
        content=True,
    )


def _literal_input(values: Sequence[Any], key_path: str | KeyPaths | None) -> _Input:
    """One literal rows list, named per value and keyed by the op's key path."""
    return _Input(
        named=RecordInput(
            keyed=True,
            records=[
                (digest_of({"values": value}), digest_of(value)) for value in values
            ],
        ),
        keys=[composite_key(value, key_path) if key_path else None for value in values],
    )


def _record_keys(plan: RecordPlan, inputs: Sequence[_Input]) -> list[str | None] | None:
    """Every record an op has before it ran, or ``None`` when a keyed op lacks one."""
    if not plan.keyed:
        return [None]
    if plan.join_inputs:
        return _join_record_keys(plan, inputs)
    keys: list[str | None] = []
    seen: set[str] = set()
    for item in inputs:
        if all(key is None for key in item.keys):
            continue
        for key in item.keys:
            if key is None:
                return None
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys or None


def _join_record_keys(
    plan: RecordPlan, inputs: Sequence[_Input]
) -> list[str | None] | None:
    """A join's records, keyed as its writer keys them: one per first-input row."""
    first = _first_input(plan, inputs)
    rows = _join_rows(first)
    if first is None or rows is None:
        return None
    keys = [
        join_row_key(None, row, join_row_paths(plan), _key_at(first.keys, position))
        for position, row in enumerate(rows)
    ]
    return None if any(key is None for key in keys) else keys


def _join_rows(first: _Input | None) -> list[Any] | None:
    """The rows a join reads off its first input: a served whole-op list's own rows,
    else the records the plan holds for it."""
    if first is None:
        return None
    return first.values if first.rows is None else first.rows


def _first_input(plan: RecordPlan, inputs: Sequence[_Input]) -> _Input | None:
    """The input the join's first declared node names, when the plan holds it."""
    nodes = plan.join_inputs
    first = nodes[0] if nodes else None
    if first is None:
        entry = _first_literal_entry(plan)
        return next(
            (item for item in inputs if item.plan_entry == entry),
            None,
        )
    for item in inputs:
        if item.declared_node == first:
            return item
    return None


def _first_literal_entry(plan: RecordPlan) -> int | None:
    """The plan index a join's first column reads, when that column is a literal."""
    join = join_description(plan.op)
    if join is None:
        return None
    return join.inputs[0] if join.inputs else None


def records_from_groups(groups: Mapping[str, list[int]]) -> list[str | None]:
    """A grouping op's record keys: this run's groups, in the order its rows first name
    them, so a group this run added or dropped is a record here."""
    return list(groups)


def _live_groups(
    plan: RecordPlan, inputs: Sequence[_Input]
) -> dict[str, list[int]] | None:
    """A reduce's groups as ``by value -> member input positions``, from the rows its
    first input holds; ``None`` for any other op or when those rows are not known before
    it runs."""
    spec = plan.op.data_spec
    if not isinstance(spec, PythonData) or not spec.by or not plan.groups_keyed:
        return None
    held = [item for item in inputs if item.values is not None]
    if not held:
        return None
    rows = held[0].values or []
    groups: dict[str, list[int]] = {}
    for position, value in enumerate(rows):
        found = _value_at_path(value, spec.by)
        if found is _UNSET:
            return None
        groups.setdefault(key_text(found), []).append(position)
    return groups


def _group_read(
    inputs: Sequence[_Input], members: Sequence[int] | None
) -> tuple[list[str], list[str], list[InputMembership]]:
    """What one reduce group read, read by the writer's own group helper so the
    planner's signature is the one the writer computes."""
    keyed, whole = split_inputs([item.named for item in inputs])
    return group_inputs(keyed, whole, list(members or ()))


def _join_row_inputs(
    plan: RecordPlan,
    inputs: Sequence[_Input],
    position: int,
    record: str | None,
    round_number: int,
) -> tuple[list[str], list[str], list[InputMembership]]:
    """What one join row read, read by the writer's own join helper so the planner's
    signature is the one the writer computes."""
    records = _planned_records(inputs, round_number)
    return join_inputs(
        plan,
        records,
        join_indexes(plan, records),
        position,
        _join_lookup_key(plan, inputs, position, record),
        round_number,
    )


def _join_lookup_key(
    plan: RecordPlan,
    inputs: Sequence[_Input],
    position: int,
    record: str | None,
) -> str | None:
    """The key a join row's further inputs are looked up by."""
    if not plan.key_paths:
        return None
    rows = _join_rows(_first_input(plan, inputs))
    if rows is None or position >= len(rows):
        return record
    return composite_key(rows[position], plan.key_paths)


def _planned_records(
    inputs: Sequence[_Input], round_number: int
) -> dict[str, NodeRecords]:
    """Each node input the plan holds, as the writer reads a finished node."""
    records: dict[str, NodeRecords] = {}
    for item in inputs:
        node = item.declared_node
        if node is None:
            continue
        named = item.named
        if item.rows is not None:
            # A served whole-op list reads as its writer read it: one unkeyed
            # record over every row its value holds.
            node_records = NodeRecords(keyed=False, values=item.rows, keys=None)
            (found,) = named.records
            if found is not None:
                node_records.digests[None, round_number] = found
            records[node] = node_records
            continue
        keys = list(item.keys) if item.keys is not None else [None] * len(named.records)
        stored_keys = item.record_keys if item.record_keys is not None else keys
        node_records = NodeRecords(
            keyed=named.keyed,
            values=[] if item.values is None else list(item.values),
            keys=stored_keys,
            content=item.content,
        )
        for at, found in enumerate(named.records):
            if found is None:
                continue
            key = stored_keys[at] if at < len(stored_keys) else None
            node_records.digests[key, round_number] = found
        records[node] = node_records
    return records


def _seed_edges(runtime_graph: RuntimeGraph) -> dict[str, list[str]]:
    """Each seed node paired with the chats reading it, so they sort after it."""
    edges: dict[str, list[str]] = {}
    for node_id, node in runtime_graph.nodes.items():
        spec = node.data_spec
        if isinstance(spec, DataFrame) and isinstance(spec.seeds, NodeRead):
            edges.setdefault(spec.seeds.node, []).append(node_id)
    return edges


def _seeded_records(
    plan: RecordPlan,
    stored: Mapping[str, list[RecordEntry]],
    runtime_graph: RuntimeGraph,
    key_paths: Mapping[str, str | KeyPaths],
) -> dict[str, NodeRecords]:
    """The planned records a node-bound seed column reads, in the seed node's items."""
    spec = plan.op.data_spec
    if not isinstance(spec, DataFrame) or not isinstance(spec.seeds, NodeRead):
        return {}
    node = spec.seeds.node
    entries = stored.get(node)
    if entries is None:
        return {}
    wrapping = _wrap(runtime_graph.nodes[node])
    if entries[0].address.record is None:
        values = entries[0].value
        if not isinstance(values, list):
            return {}
        return {
            node: NodeRecords(
                keyed=False,
                values=values,
                keys=None,
                items=[_seed_item(v, wrapping) for v in values],
            )
        }
    return {
        node: NodeRecords(
            keyed=True,
            values=[entry.value for entry in entries],
            keys=[entry.address.record for entry in entries],
            paths=key_paths.get(node),
            items=[_seed_item(entry.value, wrapping) for entry in entries],
        )
    }


def _seed_item(value: Any, wrapping: ItemWrapping | None) -> Any:
    """One seed value shaped as the seed node's own item."""
    if wrapping is ItemWrapping.TEXT:
        return {"output": _output_text(value), "value": value}
    return {"output": value} if wrapping is ItemWrapping.OUTPUT else value


def _planned_realization(
    plan: RecordPlan,
    records: list[str | None],
    position: int,
    source: RecordSource,
    seeded: Mapping[str, NodeRecords],
) -> RecordRealization | None:
    """The draw at ``position``, or ``None`` when no seed reproduces it: a per-row
    seed list of another length, or an op nothing seeds that draws fresh each run."""
    spec = plan.op.data_spec
    seeds = spec.seeds if isinstance(spec, DataFrame) else None
    if isinstance(seeds, list) and len(seeds) != len(records):
        return None
    node_records = NodeRecords(
        keyed=plan.keyed,
        values=[],
        keys=records,
    )
    item = realization(plan, node_records, seeded, position, source, unversioned=False)
    if item.production is not None:
        return None
    return RecordRealization(seed=item.seed, attempt=item.attempt)


def _counted(
    plan: RecordPlan,
    records: list[str | None] | None,
    inputs: Sequence[_Input],
) -> int:
    """How many records a missing op covers."""
    if records is not None:
        return len(records)
    if not plan.keyed:
        return 1
    keys = {key for item in inputs for key in item.keys}
    return len(keys - {None}) + (1 if None in keys else 0)


def _unserved_reader_reason(
    runtime_graph: RuntimeGraph,
    plan: ReusePlan,
    op: RuntimeOp,
    hit: Sequence[RecordEntry],
) -> str | None:
    """The reason a hit stays dispatched, or ``None`` when it is served."""
    for reader in runtime_graph.nodes.values():
        if op.node_id not in reader.dependencies:
            continue
        spec = reader.data_spec
        if isinstance(spec, DataFrame) and isinstance(spec.seeds, NodeRead):
            if spec.seeds.node == op.node_id:
                continue
        if reader.task_type != PYTHON_TASK_TYPE:
            if not _reads_literal_ref(reader, op, hit):
                return "read by a non-literal op"
            continue
        spec = reader.data_spec
        if not isinstance(spec, PythonData) or not spec.plan:
            return "value not servable"
        for entry in spec.plan:
            if entry.node != op.node_id:
                continue
            if served_column(hit, entry, _wrap(op), grouped_local_chat(op)) is None:
                return "value not servable"
    return None


def _reads_literal_ref(
    reader: RuntimeOp, producer: RuntimeOp, entries: Sequence[RecordEntry]
) -> bool:
    """Whether every reference ``reader`` makes to ``producer`` names a scalar."""
    refs = _list_refs(data_spec_dict(reader))
    if refs is None:
        return False
    to_node = [ref for ref in refs if ref.get("node") == producer.node_id]
    if not to_node:
        return False
    typed = typed_row_step(producer)
    for ref in to_node:
        values = _model_entry_values(entries, ref.get("path"), typed)
        if any(value is _UNSET for value in values):
            return False
        if _stored_path(ref.get("path")) == "" and any(
            isinstance(decoded(value), list) for value in values
        ):
            return False
    return True


def _whole_op_outcomes(
    records: list[str | None] | None, reason: str | None
) -> list[RecordOutcome]:
    """One miss row per record of an op that missed without probing."""
    return _missed_from([], [None] if records is None else records, 0, reason)


def _upstream_cause(
    plan: RecordPlan, missing: Mapping[str, str], first_misses: Mapping[str, str]
) -> str | None:
    """The first upstream node's own miss cause. A partially served input hands the
    real reason its first record missed, not the whole-op ``no entry`` its short
    cause names, so the reader that re-runs names the cause that actually happened."""
    for node in input_nodes(plan):
        found = missing.get(node)
        if found is None:
            continue
        return first_misses.get(node, found)
    return None


def _first_missed_reason(decision: ReusePlan) -> str | None:
    """The first reason among the last op's missed record outcomes."""
    if not decision.decisions:
        return None
    for outcome in decision.decisions[-1].outcomes:
        if outcome.decision is DecisionState.MISS and outcome.reason is not None:
            return outcome.reason
    return None


def _group_miss_outcomes(
    plan: RecordPlan,
    missing: Mapping[str, str],
    group_reason: str,
    slots: Sequence[GroupSlot],
) -> list[RecordOutcome]:
    """Each live group's own miss cause, or one whole-op row naming the input cause when
    this run's rows are not known before the op runs."""
    if slots:
        return [
            RecordOutcome(
                record=slot.key, decision=DecisionState.MISS, reason=slot.reason
            )
            for slot in slots
        ]
    upstream = _upstream_cause(plan, missing, {})
    cause = group_reason
    if upstream is not None and group_reason in ("unkeyed row", "input dispatched"):
        cause = f"{_UPSTREAM_MISS}: {upstream}"
    return _whole_op_outcomes(None, cause)


def _miss_cause(
    plan: RecordPlan, missing: Mapping[str, str], reason: str | None
) -> str:
    """The cause a missed node hands its dependents."""
    if reason is None:
        return "no entry"
    if reason == _UPSTREAM_MISS:
        return _upstream_cause(plan, missing, {}) or reason
    return reason


def _missed_from(
    served: Sequence[RecordOutcome],
    records: Sequence[str | None],
    position: int,
    reason: str | None = None,
) -> list[RecordOutcome]:
    """The rows already served, then every record from ``position`` as a miss carrying
    ``reason``."""
    return [
        *served,
        *(
            RecordOutcome(record=record, decision=DecisionState.MISS, reason=reason)
            for record in records[position:]
        ),
    ]


def _entry_miss_reason(entry: RecordEntry | None) -> str | None:
    """Why a stored entry cannot answer, or ``None`` when it can."""
    if entry is None:
        return "no entry"
    if entry.status is not RecordStatus.OK or is_marker(entry.value):
        return "failed entry"
    if digest_of(entry.value) != entry.value_digest:
        return "value not servable"
    return None


def read_address_entry(
    storage: JobStorage, scope: str, record: str | None, round_number: int
) -> RecordEntry | None:
    """The newest entry written at one address; a corrupt object raises."""
    try:
        body, _ = storage.load_blob(address_object_name(scope, record, round_number))
    except ArchiveNotFound:
        return None
    return read_entry(storage, RecordAddressEntry.from_body(body).digest)


def _changed_reason(
    previous: RecordEntry | None,
    *,
    spec_digest: str,
    versions: EffectVersions,
    realization: RecordRealization,
    input_digests: list[str],
    input_values: list[str],
    membership: list[InputMembership],
) -> str | None:
    """Why this record misses: the first fact that differs from its stored entry."""
    if previous is None:
        return None
    if previous.status is not RecordStatus.OK:
        return "failed entry"
    if _version_changed(previous, versions):
        return "version changed"
    if previous.spec_digest != spec_digest:
        return "spec changed"
    if previous.realization != realization:
        return "realization changed"
    if previous.membership != membership:
        return "membership changed"
    if previous.input_values != input_values:
        return "input changed"
    if previous.input_digests != input_digests:
        return "input changed"
    return "spec changed"


def _version_changed(previous: RecordEntry, versions: EffectVersions) -> bool:
    """A model revision or image the record was made with differs from this run's."""
    before = previous.versions
    return before.revision != versions.revision or before.image != versions.image
