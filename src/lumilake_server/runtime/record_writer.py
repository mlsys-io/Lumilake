"""Per-record store writer and lineage read.

The writer runs once per execution batch and, for every node it stores, writes
one entry per record: one per keyed row, or one covering the whole op, each
under ``records/<digest>.json``, then one index object per member job. An entry
names the signature digest of every record it read, so lineage walks a final
record back through what it depended on. An archive failure never fails a job
whose values were returned, and a stored value is redacted.
"""

import asyncio
import functools
import json
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any
from weakref import WeakValueDictionary

from lumilake.log import Logger
from lumilake_server.data_specs import (
    ColumnPlanEntry,
    DataFrame,
    JoinDescription,
    PlanRole,
    PythonData,
    PythonMode,
)
from lumilake_server.ops import KeyPaths, RecordKey
from lumilake_server.ops.http_fetch_ops import FETCH_MODEL
from lumilake_server.runtime.lambda_task_helpers import serialized_table, table_rows
from lumilake_server.runtime.record_keys import (
    child_count_key,
    child_key,
    composite_key,
    value_at,
)
from lumilake_server.runtime.record_store import (
    EffectVersions,
    InputMembership,
    RecordAddress,
    RecordAddressEntry,
    RecordClash,
    RecordEntry,
    RecordIndex,
    RecordIndexEntry,
    RecordRealization,
    RecordSource,
    RecordStatus,
    address_object_name,
    canonical_json,
    data_spec_dict,
    declared_seed,
    digest_of,
    effect_versions,
    entry_digest,
    entry_object_name,
    failed_record_digest,
    index_object_name,
    is_marker,
    key_text,
    literal_lists,
    membership_of,
    op_namespace,
    op_spec_digest,
    retrieval_key_column,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_graph.outputs import item_relative_path
from lumilake_server.runtime.runtime_ops import RuntimeOp
from lumilake_server.runtime.sensitive import redact_sensitive
from lumilake_server.utils.job_storage import ArchiveNotFound, JobStorage

_LAMBDA_TASK_TYPE = "python"
"""The task type a Lambda, join or parse op lowers to."""

_UNVERSIONED_TASKS = frozenset({"data_retrieval"})
"""Task types that read a source no snapshot records."""


def reads_unversioned(op: RuntimeOp) -> bool:
    """Whether the op reads a source no snapshot records: a retrieval, or a fetch from a
    URL outside the workflow."""
    return op.task_type in _UNVERSIONED_TASKS or op.model == FETCH_MODEL


_CONTENT_ADDRESSED_TASKS = frozenset({"data_retrieval"})
"""Unversioned task types whose value is a read rather than a draw."""


def content_addressed(op: RuntimeOp) -> bool:
    """Whether the op's unversioned value can be re-read and keyed on."""
    return op.task_type in _CONTENT_ADDRESSED_TASKS


_KEYED_MODES = frozenset({PythonMode.EXPAND, PythonMode.REDUCE, PythonMode.JOIN})
"""Python modes that key their own records: expand children, reduce groups and
join rows."""

_INDEX_LOCKS: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
"""One lock per job index, so batches that write one job's index take turns."""

_DIGEST_LOCKS: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
"""One lock per record digest, held across its probe, fork decision and save, so
two writers of one digest cannot both find it absent. It holds within this
server process: a store written by several processes needs a create-if-absent
put to close the race between them."""


class RecordInput:
    """One input node as a consumer reads it: whether its records are keyed, and at each
    row position of the task the identity of the record there (``None`` for a row that
    carries no record)."""

    def __init__(
        self,
        *,
        keyed: bool,
        records: Sequence[tuple[str, str] | None],
        node: str | None = None,
        keys: Sequence[str | None] | None = None,
    ) -> None:
        self.keyed = keyed
        self.records = records
        self.node = node
        """The input node's logical name, when it has one to record."""
        self.keys = keys
        """The record key at each row of ``records``, where the input has keys."""


class Draft:
    """One record's entry before it is saved: the entry at its canonical digest, and the
    signature it was signed with, so a fork re-signs the same fields with another
    realization."""

    def __init__(
        self,
        *,
        entry: RecordEntry,
        failed: bool,
        sign: Callable[..., str],
    ) -> None:
        self.entry = entry
        self.failed = failed
        self.sign = sign
        """The signature bound to this draft's spec, address and inputs; called
        with ``realization``."""

    def resigned(self, realization: RecordRealization) -> RecordEntry:
        """The entry at the digest ``realization`` gives it."""
        return self.entry.model_copy(
            update={
                "digest": self.sign(realization=realization),
                "realization": realization,
            }
        )


class NodeRecords:
    """One node's records: its values, the key of each, the path each key is at, and
    (once written) each one's digest and value digest, per round it was stored at."""

    def __init__(
        self,
        *,
        keyed: bool,
        values: list[Any],
        keys: Sequence[str | None] | None,
        paths: str | KeyPaths | None = None,
        items: list[Any] | None = None,
        entries: list[RecordEntry] | None = None,
        content: bool = False,
    ) -> None:
        self.keyed = keyed
        self.values = values
        self.keys = keys
        self.paths = paths
        self.items: list[Any] = [] if items is None else items
        self.digests: dict[tuple[str | None, int], tuple[str, str | None]] = {}
        self.entries: list[RecordEntry] = entries if entries is not None else []
        """The entries a reuse plan served, listed in the job's index."""
        self.content = content
        """A content-addressed read names each row by the value it returned, the
        identity a reusing plan names it by, rather than by its stored entry."""

    def value_at(self, position: int) -> Any:
        """The value of the record at ``position``; a node's unkeyed record is its whole
        value list."""
        return self.values[position] if self.keyed else self.values

    @property
    def lines_up(self) -> bool:
        """Whether the node's keys stand at its values' positions, so a reader may take
        them by position."""
        return (
            bool(self.entries)
            or len(self.items) == len(self.values)
            or self._groups_one_value_per_record()
        )

    def _groups_one_value_per_record(self) -> bool:
        """Whether the node's one item holds one output per record."""
        if len(self.items) != 1 or not self.values:
            return False
        output = self.items[0].get("output")
        return isinstance(output, list) and len(output) == len(self.values)

    def identity_at(self, position: int, round_number: int) -> tuple[str, str] | None:
        """The record at ``position`` as a consumer at ``round_number`` names it: its
        two digests, or ``None`` when the row has no record."""
        if self.content:
            value = content_value(self.value_at(position))
            return digest_of({"value": value}), digest_of(value)
        if not self.keyed:
            found = self._digest_at(None, round_number)
            if found is not None:
                digest, value = found
                return digest, value or ""
            value_digest = digest_of(self.values)
            return digest_of({"values": self.values}), value_digest
        key = record_key_at(self.keys, position)
        if key is None:
            return None
        found = self._digest_at(key, round_number)
        if found is not None:
            digest, value = found
            return digest, value or ""
        raise ValueError(
            f"record {key!r} at position {position} has no signature yet: every keyed"
            " node is written before its consumers"
        )

    def _digest_at(
        self, record: str | None, round_number: int
    ) -> tuple[str, str | None] | None:
        """One record's digest and value digest at a round, else at the lowest round it
        was stored at."""
        if (record, round_number) in self.digests:
            return self.digests[record, round_number]
        rounds = sorted(round_ for key, round_ in self.digests if key == record)
        if not rounds:
            return None
        return self.digests[record, rounds[0]]


class MembershipOrder:
    """One record's membership while it is collected: each input's keys in the order the
    record read them, one group per input node."""

    def __init__(self) -> None:
        self._groups: dict[str, list[str]] = {}
        self._order: list[str] = []

    def extend(self, groups: Sequence[InputMembership]) -> None:
        """Add one read step's inputs, beside the ones already collected."""
        for group in groups:
            known = self._groups.get(group.node)
            if known is None:
                self._groups[group.node] = list(group.keys)
                self._order.append(group.node)
                continue
            known.extend(key for key in group.keys if key not in known)

    def groups(self) -> list[InputMembership]:
        """The collected groups, in the order the nodes first appear."""
        return [
            InputMembership(node=node, keys=self._groups[node]) for node in self._order
        ]


class RecordPlan:
    """The per-node facts a signature needs, resolved once per batch."""

    def __init__(
        self,
        *,
        op: RuntimeOp,
        op_name: str,
        key_path: str | KeyPaths | None,
        key_paths: list[str],
        row_key_paths: list[str],
        join_inputs: list[str | None],
        join_attaches: list[tuple[str | None, str | None, bool]],
        column: str | None,
        groups_keyed: bool,
        expand_source: str | None,
        inherits_key: str | None,
        declared: RecordKey | None,
        logical_names: Mapping[str, str],
    ) -> None:
        self.op = op
        self.op_name = op_name
        self.key_path = key_path
        self.key_paths = key_paths
        self.row_key_paths = row_key_paths
        self.join_inputs = join_inputs
        self.join_attaches = join_attaches
        self.column = column
        self.groups_keyed = groups_keyed
        self.expand_source = expand_source
        self.inherits_key = inherits_key
        self.declared = declared
        self.logical_names = logical_names
        self.spec_digest = op_spec_digest(op, logical_names)
        self.scope = op_namespace(op, logical_names)

    @property
    def keyed(self) -> bool:
        return (
            self.key_path is not None
            or self.column is not None
            or bool(self.key_paths)
            or bool(self.row_key_paths)
            or self.groups_keyed
            or self.expand_source is not None
            or self.inherits_key is not None
        )

    @property
    def mode(self) -> PythonMode:
        """The python step's mode; a model op or an unset mode runs row by row."""
        return _mode_of(self.op) or PythonMode.ROW


class RecordWriter:
    """Writes one batch's records once."""

    def __init__(
        self,
        *,
        storage: JobStorage,
        enabled: bool,
        logger: Logger,
        deferred: bool = False,
    ) -> None:
        self._storage = storage
        self._enabled = enabled
        self.logger = logger
        self._deferred = deferred

    async def write(
        self,
        *,
        job_id: str,
        member_job_ids: list[str],
        round_number: int,
        runtime_graph: RuntimeGraph,
        node_task_map: Mapping[str, str],
        results: Mapping[str, Any],
        member_store: Mapping[str, bool] | None = None,
        member_rounds: Mapping[str, int] | None = None,
        node_owners: Mapping[str, set[str]] | None = None,
        served: Mapping[str, NodeRecords] | None = None,
        content_nodes: Collection[str] = (),
        alias: Mapping[str, str] | None = None,
        held: Mapping[str, RecordEntry] | None = None,
        forked: Mapping[str, str] | None = None,
        indexed: bool = True,
        deferred: bool = False,
    ) -> dict[str, list[RecordEntry]]:
        """Write the records of every node this batch produced and return the entries
        written for each producing node, by node id."""
        if not self._enabled:
            return {}
        aliases = {} if alias is None else alias
        held_entries = {} if held is None else held
        # Each drafted digest the job's phase or level commit forked, so a reader
        # of it signs over the digest the fork was saved at.
        forks = {} if forked is None else dict(forked)
        order = runtime_graph.topological_order()
        plans = resolve_plans(runtime_graph, order, served, aliases)
        records, items_of = _collect_node_records(
            runtime_graph, plans, order, node_task_map, results, served
        )
        _rebuild_aliased_ops(order, aliases, records)
        merged_ops = set(aliases.values())
        store = {} if member_store is None else member_store
        rounds_of = {} if member_rounds is None else member_rounds
        owners_of = {} if node_owners is None else node_owners
        unversioned: set[str] = set()
        written: list[tuple[RecordEntry, list[tuple[str, int]]]] = []
        per_node: dict[str, list[RecordEntry]] = {}
        written_ops = set()
        pending: list[
            tuple[
                str,
                RecordPlan,
                NodeRecords,
                list[tuple[int, list[str]]],
                EffectVersions,
            ]
        ] = []
        task_id_of: dict[str, str] = {}
        node_id_of: dict[str, str] = {}
        for node_id in order:
            target = aliases.get(node_id, node_id)
            if target != node_id and target not in plans:
                # A pass-through carries its producer's rows; they are stored already.
                continue
            if target == node_id and node_id in merged_ops:
                # Its merge step carries every live row; its own task has only the
                # computed ones.
                continue
            if target in written_ops:
                continue
            task_id = node_task_map.get(node_id)
            if task_id is None:
                continue
            plan = plans[target]
            node_records = records.get(target)
            if node_records is None:
                continue
            storing = _storing_owners(
                node_id, member_job_ids, store=store, owners=owners_of
            )
            if not storing:
                continue
            written_ops.add(target)
            if reads_unversioned(plan.op):
                unversioned.add(node_id)
            versions = effect_versions(plan.op, unversioned=node_id in unversioned)
            targets = sorted(
                (member, rounds_of.get(member, round_number)) for member in storing
            )
            task_id_of[target] = task_id
            node_id_of[target] = node_id
            pending.append(
                (target, plan, node_records, list(_members_by_round(targets)), versions)
            )
        _refuse_key_clashes(pending)
        # The check above has already refused a key clash, so no node below is
        # refused mid-batch. Committing one node before drafting the next keeps a
        # consumer's draft signed with its producer's committed digest, which a
        # fork of that producer re-signs.
        for target, plan, node_records, node_rounds, versions in pending:
            node_drafts: list[tuple[Draft, list[tuple[str, int]]]] = []
            for member_round, members in node_rounds:
                source = RecordSource(
                    job=job_id,
                    round=member_round,
                    task_id=task_id_of[target],
                    member_jobs=list(member_job_ids),
                )
                drafts = self._node_entries(
                    plan=plan,
                    node_records=node_records,
                    records=records,
                    inputs=record_inputs(
                        plan, records, member_round, plans, content_nodes, aliases
                    ),
                    items=items_of.get(node_id_of.get(target, target), []),
                    versions=versions,
                    source=source,
                    round_number=member_round,
                )
                node_drafts.extend(
                    (draft, [(member, member_round) for member in members])
                    for draft in drafts
                )
            if forks:
                node_drafts = [
                    (_through_fork(draft, forks), members)
                    for draft, members in node_drafts
                ]
            if deferred or self._deferred:
                node_written = [draft.entry for draft, _ in node_drafts]
            else:
                node_written = await self._commit_drafts(
                    [draft for draft, _ in node_drafts], held_entries
                )
            per_node.setdefault(target, []).extend(node_written)
            written.extend(
                (entry, members)
                for entry, (_, members) in zip(node_written, node_drafts)
            )
            for entry in node_written:
                _register(
                    node_records,
                    entry.address.record,
                    entry.digest,
                    entry.value_digest,
                    entry.address.round,
                )
        entries = [entry for entry, _ in written]
        if entries and (deferred or self._deferred):
            return per_node
        if entries:
            await self._write_addresses(entries)
            if not indexed:
                return per_node
            indexed_members = {
                member for _, targets in written for member, _ in targets
            }
            for member in sorted(indexed_members):
                await self._write_index(
                    member,
                    [
                        (entry, member_round)
                        for entry, targets in written
                        for target_member, member_round in targets
                        if target_member == member
                    ],
                )
            self.logger.info(
                "Record store wrote %d record(s) for job(s) %s round %d",
                len(entries),
                ", ".join(sorted(indexed_members)),
                round_number,
            )
        await self._index_served(
            member_job_ids,
            await _through_forks(self._storage, served or {}, forks),
            store=store,
            rounds=rounds_of,
            owners=owners_of,
        )
        return per_node

    def defer(self) -> None:
        """Hand this write's entries back in memory for the job to commit later."""
        self._deferred = True

    async def commit(
        self,
        pending: Sequence[tuple[str, RecordEntry]],
        *,
        member_job_ids: Sequence[str],
        member_store: Mapping[str, bool] | None = None,
        member_rounds: Mapping[str, int] | None = None,
        node_owners: Mapping[str, set[str]] | None = None,
    ) -> dict[str, str]:
        """Save a deferred write's entries once its job succeeded, then point each
        address at its newest entry and index each member's own nodes. Returns
        each drafted digest a fork replaced, mapped to the digest it was saved at,
        so a later write of the same job signs its readers over the fork.

        A value another job stored under the same digest meanwhile forks the
        entry, as the dispatch-time commit does, so no value is dropped. Entries
        arrive in write order, so a reader drafted before its producer's fork is
        re-signed over the digest that fork was saved at."""
        if not self._enabled or not pending:
            return {}
        store = {} if member_store is None else member_store
        rounds_of = {} if member_rounds is None else member_rounds
        owners_of = {} if node_owners is None else node_owners
        committed: list[tuple[RecordEntry, list[tuple[str, int]]]] = []
        forked: dict[str, str] = {}
        for node_id, entry in pending:
            members = _storing_owners(
                node_id, member_job_ids, store=store, owners=owners_of
            )
            if not members:
                continue
            original = entry.digest
            if any(digest in forked for digest in entry.input_digests):
                entry = _resign_reader(entry, forked)
            saved = await self._fork_or_save(entry)
            if saved.digest != original:
                forked[original] = saved.digest
            committed.append(
                (
                    saved,
                    [
                        (member, rounds_of.get(member, saved.address.round))
                        for member in members
                    ],
                )
            )
        if not committed:
            return forked
        await self._write_addresses([entry for entry, _ in committed])
        indexed = {member for _, targets in committed for member, _ in targets}
        for member in sorted(indexed):
            await self._write_index(
                member,
                [
                    (entry, member_round)
                    for entry, targets in committed
                    for target_member, member_round in targets
                    if target_member == member
                ],
            )
        self.logger.info(
            "Record store committed %d deferred record(s) for job(s) %s",
            len(committed),
            ", ".join(sorted(indexed)),
        )
        return forked

    async def _fork_or_save(self, entry: RecordEntry) -> RecordEntry:
        """One deferred entry: a value the store already holds at its digest answers
        instead; another value there forks the entry under a fresh realization, so
        the forked entry is saved at its own digest."""
        async with _DIGEST_LOCKS.setdefault(entry.digest, asyncio.Lock()):
            stored = await asyncio.to_thread(read_entry, self._storage, entry.digest)
            if stored is not None:
                if (
                    entry.status is RecordStatus.FAILED
                    or stored.value_digest == entry.value_digest
                ):
                    return stored
                entry = self._resign(entry)
            await asyncio.to_thread(self._save_entry, entry)
            return entry

    @staticmethod
    def _resign(entry: RecordEntry) -> RecordEntry:
        """A stored entry re-signed under a realization nothing reproduces, so the
        forked value gets a digest of its own."""
        return _resigned(
            entry,
            input_digests=list(entry.input_digests),
            realization=_draw_unique_to(entry.source, entry.realization.seed),
        )

    async def _write_addresses(self, entries: Sequence[RecordEntry]) -> None:
        """Point each written record's address at its newest entry, concurrently."""
        await asyncio.gather(
            *(asyncio.to_thread(self._save_address, entry) for entry in entries)
        )

    def _save_address(self, entry: RecordEntry) -> None:
        """Save one record's newest entry at its own address object."""
        self._storage.save_blob(
            address_object_name(
                entry.address.scope, entry.address.record, entry.address.round
            ),
            RecordAddressEntry(digest=entry.digest, written_at=entry.written_at).body(),
            "application/json",
        )

    async def _index_served(
        self,
        member_job_ids: list[str],
        served: Mapping[str, NodeRecords],
        *,
        store: Mapping[str, bool],
        rounds: Mapping[str, int],
        owners: Mapping[str, set[str]],
    ) -> None:
        """List the entries a reuse plan served in each storing member's index."""
        for node_id, node_records in served.items():
            if not node_records.entries:
                continue
            members = _storing_owners(
                node_id, member_job_ids, store=store, owners=owners
            )
            for member in members:
                await self._write_index(
                    member,
                    [
                        (entry, rounds.get(member, entry.address.round))
                        for entry in node_records.entries
                    ],
                )

    async def _commit_drafts(
        self, drafts: Sequence[Draft], held: Mapping[str, RecordEntry]
    ) -> list[RecordEntry]:
        """Save one node's drafts concurrently and return the entry each one registered,
        in draft order."""
        return await asyncio.gather(
            *(self._commit_draft(draft, held) for draft in drafts)
        )

    async def _commit_draft(
        self, draft: Draft, held: Mapping[str, RecordEntry]
    ) -> RecordEntry:
        """Save one draft under its digest's lock."""
        async with _DIGEST_LOCKS.setdefault(draft.entry.digest, asyncio.Lock()):
            plan_held = held.get(draft.entry.digest)
            if plan_held is not None and (
                draft.failed or plan_held.value_digest == draft.entry.value_digest
            ):
                return plan_held
            stored = await asyncio.to_thread(
                read_entry, self._storage, draft.entry.digest
            )
            if stored is not None and (
                draft.failed or stored.value_digest == draft.entry.value_digest
            ):
                return stored
            entry = draft.entry
            if stored is not None:
                entry = draft.resigned(
                    _draw_unique_to(draft.entry.source, draft.entry.realization.seed)
                )
            await asyncio.to_thread(self._save_entry, entry)
            return entry

    def _save_entry(self, entry: RecordEntry) -> None:
        """Save one probed entry: a fresh digest its probe found absent, or a fork of
        one that holds another value."""
        self._storage.save_blob(
            entry_object_name(entry.digest),
            entry.body(),
            "application/json",
        )

    def _node_entries(
        self,
        *,
        plan: RecordPlan,
        node_records: NodeRecords,
        records: Mapping[str, NodeRecords],
        inputs: Sequence[RecordInput],
        items: Sequence[Mapping[str, Any]],
        versions: EffectVersions,
        source: RecordSource,
        round_number: int,
    ) -> list[Draft]:
        """One draft per record of this node: one per key, or one whole-op, at the
        signature its inputs decide."""
        if (
            plan.mode is PythonMode.EXPAND
            and (expand_source := plan.expand_source) is not None
        ):
            return self._child_entries(
                plan=plan,
                node_records=node_records,
                records=records,
                inputs=inputs,
                items=items,
                parent=records.get(expand_source),
                versions=versions,
                source=source,
            )
        if plan.mode is PythonMode.REDUCE:
            return self._group_entries(
                plan=plan,
                node_records=node_records,
                items=items,
                groups=_first_input(plan, records),
                inputs=inputs,
                versions=versions,
                source=source,
            )
        if plan.mode is PythonMode.JOIN:
            return self._join_entries(
                plan=plan,
                node_records=node_records,
                records=records,
                versions=versions,
                source=source,
                round_number=round_number,
            )
        positions = range(len(node_records.keys or [])) if plan.keyed else range(1)
        drafts: list[Draft] = []
        for position in positions:
            record = record_key_at(node_records.keys, position) if plan.keyed else None
            if plan.keyed and record is None:
                continue
            raw = node_records.value_at(position)
            input_digests, input_values, read = position_inputs(
                inputs, position, keyed=plan.keyed
            )
            drafts.append(
                self._value_draft(
                    plan=plan,
                    record=record,
                    raw=raw,
                    input_digests=input_digests,
                    input_values=input_values,
                    realization=realization(
                        plan,
                        node_records,
                        records,
                        position,
                        source,
                        unversioned=reads_unversioned(plan.op),
                    ),
                    versions=versions,
                    source=source,
                    membership=read,
                )
            )
        return drafts

    def _child_entries(
        self,
        *,
        plan: RecordPlan,
        node_records: NodeRecords,
        records: Mapping[str, NodeRecords],
        inputs: Sequence[RecordInput],
        items: Sequence[Mapping[str, Any]],
        parent: NodeRecords | None,
        versions: EffectVersions,
        source: RecordSource,
    ) -> list[Draft]:
        """One draft per expand child, keyed by its parent's key and its index among
        that parent's children, as the step reports them, and one per parent this run
        expanded, holding how many children it has, so a parent that expands to nothing
        still has a record the next run can serve."""
        entries: list[Draft] = []
        for item in items:
            if item.get("served"):
                # The store answered this parent's child; the plan indexes its entry.
                continue
            parent_index = _index_field(item, "parent")
            parent_key = (
                None
                if parent is None or not parent.lines_up
                else record_key_at(parent.keys, parent_index)
            )
            if parent_key is None:
                continue
            input_digests, input_values, read = position_inputs(
                inputs, parent_index, keyed=True
            )
            entries.append(
                self._value_draft(
                    plan=plan,
                    record=child_key(parent_key, _index_field(item, "child")),
                    raw=item.get("output"),
                    input_digests=input_digests,
                    input_values=input_values,
                    realization=realization(
                        plan,
                        node_records,
                        records,
                        parent_index,
                        source,
                        unversioned=reads_unversioned(plan.op),
                    ),
                    versions=versions,
                    source=source,
                    membership=read,
                )
            )
        entries.extend(
            self._count_entries(
                plan=plan,
                node_records=node_records,
                records=records,
                inputs=inputs,
                items=items,
                parent=parent,
                versions=versions,
                source=source,
            )
        )
        return entries

    def _count_entries(
        self,
        *,
        plan: RecordPlan,
        node_records: NodeRecords,
        records: Mapping[str, NodeRecords],
        inputs: Sequence[RecordInput],
        items: Sequence[Mapping[str, Any]],
        parent: NodeRecords | None,
        versions: EffectVersions,
        source: RecordSource,
    ) -> list[Draft]:
        """One draft per live parent holding its child count, so a parent that expanded
        to nothing is still answered from the store."""
        if parent is None or not parent.lines_up:
            return []
        counts: dict[int, int] = {}
        served: set[int] = set()
        for item in items:
            parent_index = _index_field(item, "parent")
            if item.get("served"):
                served.add(parent_index)
                continue
            counts[parent_index] = counts.get(parent_index, 0) + 1
        entries: list[Draft] = []
        for parent_index in range(len(parent.keys or [])):
            parent_key = record_key_at(parent.keys or [], parent_index)
            if parent_key is None or parent_index in served:
                continue
            count = counts.get(parent_index, 0)
            input_digests, input_values, read = position_inputs(
                inputs, parent_index, keyed=True
            )
            entries.append(
                self._draft(
                    plan=plan,
                    record=child_count_key(parent_key),
                    value=count,
                    value_hash=digest_of(count),
                    failed=False,
                    input_digests=input_digests,
                    input_values=input_values,
                    realization=realization(
                        plan,
                        node_records,
                        records,
                        parent_index,
                        source,
                        unversioned=False,
                    ),
                    versions=versions,
                    source=source,
                    membership=read,
                )
            )
        return entries

    def _group_entries(
        self,
        *,
        plan: RecordPlan,
        node_records: NodeRecords,
        items: Sequence[Mapping[str, Any]],
        groups: NodeRecords | None,
        inputs: Sequence[RecordInput],
        versions: EffectVersions,
        source: RecordSource,
    ) -> list[Draft]:
        """One draft per reduce group, keyed by its ``by`` value and listing the ordered
        keys and digests of the members it read."""
        keyed, whole = split_inputs(inputs)
        entries: list[Draft] = []
        for item in items:
            if item.get("served"):
                # The store answered this group; the plan indexes its own entry.
                continue
            record = _group_key(item, groups)
            if record is None:
                continue
            wanted = item.get("members")
            member_keys: list[str] = []
            for member in wanted if isinstance(wanted, list) else []:
                if not isinstance(member, int):
                    continue
                if groups is not None:
                    member_keys.append(_member_key(groups, member))
            input_digests, input_values, read = group_inputs(
                keyed,
                whole,
                (
                    [member for member in wanted if isinstance(member, int)]
                    if isinstance(wanted, list)
                    else []
                ),
            )
            entries.append(
                self._value_draft(
                    plan=plan,
                    record=record,
                    raw=item.get("output"),
                    input_digests=input_digests,
                    input_values=input_values,
                    realization=RecordRealization(),
                    versions=versions,
                    source=source,
                    member_keys=member_keys,
                    membership=read,
                )
            )
        return entries

    def _join_entries(
        self,
        *,
        plan: RecordPlan,
        node_records: NodeRecords,
        records: Mapping[str, NodeRecords],
        versions: EffectVersions,
        source: RecordSource,
        round_number: int,
    ) -> list[Draft]:
        """One draft per join output row, under the key it was given when the node's
        records were keyed."""
        indexes = join_indexes(plan, records)
        entries: list[Draft] = []
        for position, unfailed in enumerate(node_records.values):
            record = None if node_records.keys is None else node_records.keys[position]
            if record is None:
                continue
            value, failed = _record_value(unfailed)
            value_hash = None if failed else digest_of(value)
            input_digests, input_values, read = join_inputs(
                plan,
                records,
                indexes,
                position,
                composite_key(value, plan.key_paths) if plan.key_paths else None,
                round_number,
            )
            entries.append(
                self._draft(
                    plan=plan,
                    record=record,
                    value=value,
                    value_hash=value_hash,
                    failed=failed,
                    input_digests=input_digests,
                    input_values=input_values,
                    realization=RecordRealization(),
                    versions=_row_versions(
                        versions, value_hash=value_hash, failed=failed
                    ),
                    source=source,
                    membership=read,
                )
            )
        return entries

    def _value_draft(
        self,
        *,
        plan: RecordPlan,
        record: str | None,
        raw: Any,
        input_digests: list[str],
        input_values: list[str],
        realization: RecordRealization,
        versions: EffectVersions,
        source: RecordSource,
        membership: list[InputMembership] | None = None,
        member_keys: list[str] | None = None,
    ) -> Draft:
        """One record's draft from the value its task produced, failed or not."""
        value, failed = _record_value(raw)
        value_hash = None if failed else digest_of(value)
        return self._draft(
            plan=plan,
            record=record,
            value=value,
            value_hash=value_hash,
            failed=failed,
            input_digests=input_digests,
            input_values=input_values,
            realization=realization,
            versions=_row_versions(versions, value_hash=value_hash, failed=failed),
            source=source,
            membership=membership,
            member_keys=member_keys,
        )

    def _draft(
        self,
        *,
        plan: RecordPlan,
        record: str | None,
        value: Any,
        value_hash: str | None,
        failed: bool,
        input_digests: list[str],
        input_values: list[str],
        realization: RecordRealization,
        versions: EffectVersions,
        source: RecordSource,
        membership: list[InputMembership] | None = None,
        member_keys: list[str] | None = None,
    ) -> Draft:
        """One record's draft, at the signature its inputs decide and signed so a fork
        can re-sign it; ``write`` probes each draft's digest."""
        address = RecordAddress(
            op=plan.op_name,
            record=record,
            round=source.round,
            scope=plan.scope,
        )
        sign = functools.partial(
            failed_record_digest if failed else entry_digest,
            spec_digest=plan.spec_digest,
            address=address,
            input_digests=input_digests,
            input_values=input_values,
            versions=versions,
            membership=membership,
        )
        return Draft(
            sign=sign,
            entry=RecordEntry(
                digest=sign(realization=realization),
                address=address,
                spec_digest=plan.spec_digest,
                status=RecordStatus.FAILED if failed else RecordStatus.OK,
                value=redact_sensitive(value),
                value_digest=value_hash,
                input_digests=input_digests,
                input_values=input_values,
                member_keys=member_keys or [],
                membership=membership or [],
                realization=realization,
                versions=versions,
                source=source,
                written_at=time.time(),
            ),
            failed=failed,
        )

    async def _write_index(
        self, job_id: str, additions: Sequence[tuple[RecordEntry, int]]
    ) -> None:
        """Add one batch's entries to one job's index object in one save."""
        async with _INDEX_LOCKS.setdefault(job_id, asyncio.Lock()):
            known = await asyncio.to_thread(read_index, self._storage, job_id)
            listed: dict[tuple[str, str | None, int, str | None], str] = (
                {
                    (
                        known_entry.op,
                        known_entry.record,
                        known_entry.round,
                        known_entry.inputs,
                    ): known_entry.digest
                    for known_entry in known.entries
                }
                if known is not None
                else {}
            )
            for entry, member_round in additions:
                listed[
                    entry.address.op,
                    entry.address.record,
                    member_round,
                    (
                        None
                        if entry.address.record is not None
                        else digest_of(entry.input_digests)
                    ),
                ] = entry.digest
            index = RecordIndex(
                job=job_id,
                entries=[
                    RecordIndexEntry(
                        op=op,
                        record=record,
                        round=round_,
                        digest=digest,
                        inputs=inputs,
                    )
                    for (op, record, round_, inputs), digest in sorted(
                        listed.items(), key=_index_order
                    )
                ],
            )
            await asyncio.to_thread(
                self._storage.save_blob,
                index_object_name(job_id),
                index.body(),
                "application/json",
            )


async def _through_forks(
    storage: JobStorage,
    served: Mapping[str, NodeRecords],
    forked: Mapping[str, str],
) -> dict[str, NodeRecords]:
    """The served records with each forked digest replaced by the entry this job
    saved for it, so a job whose phase forked a producer lists, and reads, its
    own fork rather than the value another job stored there."""
    if not forked:
        return dict(served)
    forks = await asyncio.gather(
        *(
            asyncio.to_thread(read_entry, storage, digest)
            for digest in set(forked.values())
        )
    )
    saved = {fork.digest: fork for fork in forks if fork is not None}
    out: dict[str, NodeRecords] = {}
    for node_id, node_records in served.items():
        entries = [
            (
                saved.get(forked[entry.digest], entry)
                if entry.digest in forked and forked[entry.digest] in saved
                else entry
            )
            for entry in node_records.entries
        ]
        out[node_id] = NodeRecords(
            keyed=node_records.keyed,
            values=node_records.values,
            keys=node_records.keys,
            paths=node_records.paths,
            items=node_records.items,
            entries=entries,
        )
        for entry in entries:
            out[node_id].digests[entry.address.record, entry.address.round] = (
                entry.digest,
                entry.value_digest,
            )
    return out


def _index_order(
    item: tuple[tuple[str, str | None, int, str | None], str],
) -> tuple[str, int, str, int, str]:
    """A record index's sort key, by op, record, round and input identity, as an index
    lists them."""
    (op, record, round_, inputs), _ = item
    return (op, 0 if record is None else 1, record or "", round_, inputs or "")


def _refuse_key_clashes(
    pending: Sequence[
        tuple[
            str,
            RecordPlan,
            NodeRecords,
            Sequence[tuple[int, list[str]]],
            EffectVersions,
        ]
    ],
) -> None:
    """Refuse before any node of the batch is drafted or committed: two records of
    one node at one round whose key text collides (``1`` and ``"1"``) would write
    one address, and an earlier node's entries must not outlive the refusal."""
    for _, plan, node_records, member_rounds, _ in pending:
        for member_round, _ in member_rounds:
            _refuse_duplicate_keys(plan, node_records, member_round)


def _refuse_duplicate_keys(
    plan: RecordPlan, node_records: NodeRecords, round_number: int
) -> None:
    """Refuse two records of one node, at one round, that share a key and carry
    different values. An identical repeat is one record written twice, as a
    ``pairing: shared`` keyed chat emits it. A reduce or expand keys its own
    records, so its plan is not keyed and its item keys are what collide."""
    if node_records.keys is None:
        return
    seen: dict[str, Any] = {}
    for position, key in enumerate(node_records.keys):
        if key is None:
            continue
        value = node_records.values[position]
        if key not in seen:
            seen[key] = value
            continue
        if canonical_json(seen[key]) != canonical_json(value):
            reason = (
                f"op '{plan.op_name}' has two records under key"
                f" {key!r} at round {round_number}"
            )
            raise RecordClash(
                op=plan.op_name,
                record=key,
                round_number=round_number,
                reason=reason,
            )


def _resign_reader(entry: RecordEntry, forked: Mapping[str, str]) -> RecordEntry:
    """A reader re-signed over the digests its forked producers were saved at, so its
    lineage names this job's fork rather than the other job's record."""
    return _resigned(
        entry,
        input_digests=[forked.get(digest, digest) for digest in entry.input_digests],
        realization=entry.realization,
    )


def _resigned(
    entry: RecordEntry,
    *,
    input_digests: list[str],
    realization: RecordRealization,
) -> RecordEntry:
    """One entry re-signed over its existing spec, values, versions and membership
    but other input digests and another draw, so a fork or a reader of a fork lands
    at the digest it was saved under."""
    sign = _signer(entry, input_digests)
    return entry.model_copy(
        update={
            "input_digests": input_digests,
            "digest": sign(realization=realization),
            "realization": realization,
        }
    )


def _through_fork(draft: Draft, forked: Mapping[str, str]) -> Draft:
    """One draft with each input digest a fork replaced signed over the digest this
    job saved it at, its signer rebuilt so a later fork of it signs the same
    digests it lists."""
    if not any(digest in forked for digest in draft.entry.input_digests):
        return draft
    entry = _resign_reader(draft.entry, forked)
    return Draft(
        entry=entry,
        failed=draft.failed,
        sign=_signer(entry, entry.input_digests),
    )


def _signer(entry: RecordEntry, input_digests: Sequence[str]) -> Callable[..., str]:
    """The signature bound to one entry's spec, address, values, versions and
    membership, over the input digests given, so a re-signed entry and any later
    fork of it both sign the digests it actually lists."""
    return functools.partial(
        failed_record_digest if entry.status is RecordStatus.FAILED else entry_digest,
        spec_digest=entry.spec_digest,
        address=entry.address,
        input_digests=list(input_digests),
        input_values=entry.input_values,
        versions=entry.versions,
        membership=entry.membership,
    )


def _register(
    node_records: NodeRecords,
    record: str | None,
    digest: str,
    value_hash: str | None,
    round_number: int,
) -> None:
    """Register one committed record's digest in this batch."""
    node_records.digests[record, round_number] = (digest, value_hash)


def _record_value(value: Any) -> tuple[Any, bool]:
    """One record's value and whether it is a failed record's marker, decoded when the
    task delivered it as JSON text."""
    if is_marker(value):
        return value, True
    read = decoded(value)
    if is_marker(read):
        return read, True
    return value, False


def decoded(value: Any) -> Any:
    """A task's output can reach the writer as its JSON text; a marker written that way
    is still a marker."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def record_key_at(keys: Sequence[str | None] | None, position: int) -> str | None:
    """The key of the record at ``position``, or ``None`` when the node holds fewer
    keys than the row a reader asks about: a whole-op node carries one key for every
    row it feeds."""
    if keys is None or position >= len(keys):
        return None
    return keys[position]


def _storing_owners(
    node_id: str,
    member_job_ids: Sequence[str],
    *,
    store: Mapping[str, bool],
    owners: Mapping[str, set[str]],
) -> list[str]:
    """The members that own ``node_id`` and asked for the store; an unknown owner stores
    for every member."""
    owning = owners.get(node_id)
    candidates = (
        list(member_job_ids)
        if owning is None
        else [member for member in member_job_ids if member in owning]
    )
    if not store:
        return candidates
    return [member for member in candidates if store.get(member, False)]


def _members_by_round(
    targets: Sequence[tuple[str, int]],
) -> list[tuple[int, list[str]]]:
    """The members that store a node, grouped by the round each stores it at, in round
    order."""
    grouped: dict[int, list[str]] = {}
    for member, member_round in targets:
        grouped.setdefault(member_round, []).append(member)
    return sorted((member_round, members) for member_round, members in grouped.items())


def _node_items(response: Any) -> list[Mapping[str, Any]]:
    """The items one task returned, as objects, with each one's own fields (an expand's
    ``parent`` and ``child``, a reduce's ``members``) kept."""
    payload = response
    if isinstance(payload, Mapping) and isinstance(payload.get("value"), Mapping):
        payload = payload["value"]
    if not isinstance(payload, Mapping):
        return []
    items = payload.get("items")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, Mapping)]


def _index_field(item: Mapping[str, Any], field: str) -> int:
    """An expand item's ``parent`` or ``child`` index; a missing one raises."""
    value = item.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expand item has no {field} index: {item!r}")
    return value


def _group_key(item: Mapping[str, Any], groups: NodeRecords | None) -> str | None:
    """A reduce item's group key: its ``by`` value, or, for the group of one row whose
    ``by`` could not be read, that row's key or its value digest."""
    value = item.get("key")
    if value is not None:
        return key_text(value)
    members = item.get("members")
    if groups is None or not isinstance(members, list) or len(members) != 1:
        return None
    member = members[0]
    if not isinstance(member, int):
        return None
    return _member_key(groups, member)


def _member_key(groups: NodeRecords, member: int) -> str:
    """The name a reduce lists one member by: its own key, or, when the input is a
    single whole-op record, that record's value digest, which is the same for every
    member it feeds."""
    key = record_key_at(groups.keys, member)
    if key is not None:
        return key
    if member < len(groups.values):
        return digest_of(groups.values[member])
    return digest_of(groups.values)


def _first_input(
    plan: RecordPlan, records: Mapping[str, NodeRecords]
) -> NodeRecords | None:
    """The op's first input's records, or ``None`` with none stored."""
    nodes = plan.join_inputs or input_nodes(plan)
    first = nodes[0] if nodes else None
    return None if first is None else records.get(first)


def _entry_node(entries: Sequence[ColumnPlanEntry], index: int) -> str | None:
    """The node one plan index reads, or ``None`` for a literal entry."""
    return entries[index].node if 0 <= index < len(entries) else None


def join_description(op: RuntimeOp) -> JoinDescription | None:
    """The join description a python step's spec carries, when it is a join."""
    spec = op.data_spec
    return spec.join if isinstance(spec, PythonData) else None


def join_input_nodes(op: RuntimeOp) -> list[str | None]:
    """A join's inputs in ``JoinDescription.inputs`` order, ``None`` for a literal."""
    spec = op.data_spec
    if not isinstance(spec, PythonData) or spec.join is None:
        return []
    return [_entry_node(spec.plan, index) for index in spec.join.inputs]


def join_attach_nodes(op: RuntimeOp) -> list[tuple[str | None, str | None, bool]]:
    """Each join attach's value and source node, and whether it is the first input."""
    spec = op.data_spec
    if not isinstance(spec, PythonData) or spec.join is None:
        return []
    return [
        (
            _entry_node(spec.plan, value_index),
            _entry_node(spec.plan, source_index),
            first,
        )
        for _, value_index, source_index, first in spec.join.attach
    ]


def literal_entry(plan: RecordPlan, index: int) -> int | None:
    """The plan index of one literal rows list, when the list comes from a plan."""
    entries = data_spec_dict(plan.op).get("plan")
    if not isinstance(entries, list):
        return None
    literal = [at for at, entry in enumerate(entries) if _is_literal_entry(entry)]
    return None if index >= len(literal) else literal[index]


def position_inputs(
    inputs: Sequence[RecordInput], position: int, *, keyed: bool
) -> tuple[list[str], list[str], list[InputMembership]]:
    """What one record read, in its inputs' declared order: at its position for a keyed
    input, or every record of one too short for it, with each input's record keys in the
    order it read them."""
    digests: list[str] = []
    values: list[str] = []
    read: list[tuple[str, list[str | None]]] = []
    for input_node in inputs:
        keys = input_node.keys
        if keyed and input_node.keyed and position < len(input_node.records):
            taken = [input_node.records[position]]
            at = [position]
        else:
            taken = list(input_node.records)
            at = list(range(len(taken)))
        read.append(
            (
                input_node.node or "",
                [
                    keys[index] if keys is not None and index < len(keys) else None
                    for index in at
                ],
            )
        )
        for found in taken:
            if found is None:
                continue
            digests.append(found[0])
            values.append(found[1])
    return digests, values, membership_of(read)


def split_inputs(
    inputs: Sequence[RecordInput],
) -> tuple[list[RecordInput], list[RecordInput]]:
    """A reduce's inputs split into the ones it reads one row of per member and the ones
    it reads whole."""
    keyed = [input_node for input_node in inputs if input_node.keyed]
    whole = [input_node for input_node in inputs if not input_node.keyed]
    return keyed, whole


def content_value(value: Any) -> Any:
    """What an unversioned read's record is addressed by: the returned values."""
    if isinstance(value, Mapping):
        table = value.get("table")
        if isinstance(table, str):
            return {"rows": _decoded_table(table)}
        if isinstance(table, Mapping) and isinstance(table.get("df"), str):
            return {"rows": _decoded_table(table["df"])}
    if isinstance(value, list):
        return [content_value(item) for item in value]
    return value


def _decoded_table(table: str) -> Any:
    try:
        return json.loads(table)
    except ValueError:
        return table


def content_input(produced: NodeRecords) -> RecordInput:
    """One input named by each record's value, in record order."""
    positions = range(len(produced.values)) if produced.keyed else range(1)
    records: list[tuple[str, str] | None] = []
    for position in positions:
        value = content_value(produced.value_at(position))
        records.append((digest_of({"value": value}), digest_of(value)))
    return RecordInput(keyed=produced.keyed, records=records)


def group_inputs(
    keyed: Sequence[RecordInput],
    whole: Sequence[RecordInput],
    members: Sequence[int],
) -> tuple[list[str], list[str], list[InputMembership]]:
    """What one reduce group read: its members' keyed rows, then whole inputs."""
    digests: list[str] = []
    values: list[str] = []
    read = MembershipOrder()
    for member in members:
        member_digests, member_values, member_membership = position_inputs(
            keyed, member, keyed=True
        )
        digests.extend(member_digests)
        values.extend(member_values)
        read.extend(member_membership)
    whole_digests, whole_values, whole_membership = position_inputs(
        whole, 0, keyed=False
    )
    digests.extend(whole_digests)
    values.extend(whole_values)
    read.extend(whole_membership)
    return digests, values, read.groups()


def record_inputs(
    plan: RecordPlan,
    records: Mapping[str, NodeRecords],
    round_number: int,
    plans: Mapping[str, RecordPlan],
    content_nodes: Collection[str] = (),
    alias: Mapping[str, str] | None = None,
) -> list[RecordInput]:
    """The inputs a node reads, in its declared order, at ``round_number``, each literal
    rows list included at the row's position."""
    aliases = {} if alias is None else alias
    inputs: list[RecordInput] = []
    for node in input_nodes(plan):
        source = aliases.get(node, node)
        name = plan.logical_names.get(node, node)
        produced = records.get(source)
        if produced is not None:
            addressing = (
                content_addressed(plans[source].op)
                if source in plans
                else source in content_nodes
            )
            if addressing:
                inputs.append(_named_input(content_input(produced), name, produced))
                continue
            positions = range(len(produced.values)) if produced.keyed else range(1)
            inputs.append(
                _named_input(
                    RecordInput(
                        keyed=produced.keyed,
                        records=[
                            produced.identity_at(position, round_number)
                            for position in positions
                        ],
                    ),
                    name,
                    produced,
                )
            )
            continue
        values = input_values(plan.op, node)
        inputs.append(
            RecordInput(
                keyed=False,
                records=[
                    (digest_of({"node": node, "values": values}), digest_of(values))
                ],
            )
        )
    for rows in literal_rows(plan):
        inputs.append(
            RecordInput(
                keyed=True,
                records=[
                    (digest_of({"values": value}), digest_of(value)) for value in rows
                ],
            )
        )
    return inputs


def _named_input(named: RecordInput, node: str, produced: NodeRecords) -> RecordInput:
    """One input carrying its node's logical name and each record's key."""
    positions = range(len(produced.values)) if produced.keyed else range(1)
    keys = [] if produced.keys is None else produced.keys
    return RecordInput(
        keyed=named.keyed,
        records=named.records,
        node=node,
        keys=[
            keys[position] if position < len(keys) else None for position in positions
        ],
    )


def join_indexes(
    plan: RecordPlan, records: Mapping[str, NodeRecords]
) -> dict[str, dict[str, int]]:
    """For each keyed further input, the position of the first row carrying each ``by``
    key."""
    indexes: dict[str, dict[str, int]] = {}
    for node in _join_looked_up_nodes(plan):
        produced = records.get(node)
        if produced is None or not produced.keyed:
            continue
        found: dict[str, int] = {}
        for position, row in enumerate(produced.values):
            key = composite_key(row, plan.key_paths)
            if key is not None and key not in found:
                found[key] = position
        indexes[node] = found
    return indexes


def _join_looked_up_nodes(plan: RecordPlan) -> list[str]:
    """The keyed inputs a join looks a row up in: further inputs and attach sources."""
    nodes = plan.join_inputs or input_nodes(plan)
    sources = [source for _, source, _ in plan.join_attaches]
    return [
        node
        for node in [*(nodes[1:]), *sources]
        if node is not None and node not in nodes[:1]
    ]


def join_inputs(
    plan: RecordPlan,
    records: Mapping[str, NodeRecords],
    indexes: Mapping[str, Mapping[str, int]],
    position: int,
    key: str | None,
    round_number: int,
) -> tuple[list[str], list[str], list[InputMembership]]:
    """What one join row read, its first input by position, the rest by their own."""
    nodes = plan.join_inputs or input_nodes(plan)
    digests: list[str] = []
    values: list[str] = []
    membership = MembershipOrder()
    for offset, node in enumerate(nodes):
        if node is None:
            # A literal column's rows are named once, by its own list.
            continue
        name = plan.logical_names.get(node, node)
        produced = records.get(node)
        if produced is None:
            side = input_values(plan.op, node)
            digests.append(digest_of({"node": node, "values": side}))
            values.append(digest_of(side))
            continue
        by_position = offset == 0 or not produced.keyed
        at = (
            [position]
            if by_position
            else _joined_positions(produced, indexes.get(node, {}), key)
        )
        for spot in at:
            identity = produced.identity_at(spot, round_number)
            if identity is None:
                continue
            digests.append(identity[0])
            values.append(identity[1])
        keys = [
            found
            for found in (
                [record_key_at(produced.keys, position)]
                if by_position
                else [record_key_at(produced.keys, spot) for spot in at]
            )
            if found is not None
        ]
        membership.extend(membership_of([(name, keys)]))
    for pair, group in _attach_reads(
        plan, records, indexes, position, key, round_number
    ):
        digests.append(pair[0])
        values.append(pair[1])
        membership.extend([group])
    for row in _literal_rows_at(plan, key):
        digests.append(digest_of({"values": [row]}))
        values.append(digest_of(row))
    return digests, values, membership.groups()


def _joined_positions(
    produced: NodeRecords, index: Mapping[str, int], key: str | None
) -> list[int]:
    """The positions a further join input contributes: the row its index holds for
    the join key, none for a key no row carries, or every row of an input whose rows
    do not carry those paths at all."""
    if key is None:
        return []
    position = index.get(key)
    if position is not None:
        return [position]
    return [] if index else list(range(len(produced.values)))


def _attach_reads(
    plan: RecordPlan,
    records: Mapping[str, NodeRecords],
    indexes: Mapping[str, Mapping[str, int]],
    position: int,
    key: str | None,
    round_number: int,
) -> list[tuple[tuple[str, str], InputMembership]]:
    """What one join row read through its attaches, each record with its key group."""
    found: list[tuple[tuple[str, str], InputMembership]] = []
    for value_node, source_node, first_source in plan.join_attaches:
        source = None if source_node is None else records.get(source_node)
        values = None if value_node is None else records.get(value_node)
        source_position = _attach_source_position(
            source, indexes.get(source_node or "", {}), position, key, first_source
        )
        if source is not None and source_position is not None:
            identity = source.identity_at(source_position, round_number)
            if identity is not None:
                found.append(
                    (
                        identity,
                        InputMembership(
                            node=plan.logical_names.get(
                                source_node or "", source_node or ""
                            ),
                            keys=[
                                key
                                for key in [record_key_at(source.keys, source_position)]
                                if key is not None
                            ],
                        ),
                    )
                )
        if values is None:
            continue
        node_name = plan.logical_names.get(value_node or "", value_node or "")
        positions = _attach_value_positions(source, values, source_position)
        for at in positions:
            identity = values.identity_at(at, round_number)
            if identity is not None:
                found.append(
                    (
                        identity,
                        InputMembership(
                            node=node_name,
                            keys=[
                                key
                                for key in [record_key_at(values.keys, at)]
                                if key is not None
                            ],
                        ),
                    )
                )
    return found


def _attach_source_position(
    source: NodeRecords | None,
    index: Mapping[str, int],
    position: int,
    key: str | None,
    first_source: bool,
) -> int | None:
    """The position of the source row one output row's attach came from."""
    if source is None:
        return None
    if not source.keyed:
        return 0
    if first_source:
        return position if position < len(source.values) else None
    return None if key is None else index.get(key)


def _attach_value_positions(
    source: NodeRecords | None,
    values: NodeRecords,
    source_position: int | None,
) -> Sequence[int]:
    """The value records one join row names through its source row."""
    if not values.keyed:
        return [0]
    if source is None or not source.keyed:
        return range(len(values.values))
    if source_position is None:
        return []
    rows = source.values
    if len(values.values) == len(rows):
        return [source_position]
    live = [
        index
        for index, row in enumerate(rows)
        if not (is_marker(row) or is_marker(decoded(row)))
    ]
    return [] if source_position not in live else [live.index(source_position)]


def _joined_records(
    produced: NodeRecords,
    index: Mapping[str, int],
    key: str | None,
    round_number: int,
) -> list[tuple[str, str] | None]:
    """The records a further join input contributes: the row its index holds for the
    join key, nothing for a key no row carries, or every record of an input whose rows
    do not carry those paths at all."""
    if key is None:
        return [None]
    position = index.get(key)
    if position is not None:
        return [produced.identity_at(position, round_number)]
    if index:
        return [None]
    return [
        produced.identity_at(position, round_number)
        for position in range(len(produced.values))
    ]


def _literal_rows_at(plan: RecordPlan, key: str | None) -> list[Any]:
    """The literal row each of the op's literal lists carries at ``key``."""
    if key is None:
        return []
    return [
        row
        for rows in literal_rows(plan)
        for row in rows
        if composite_key(row, plan.key_paths) == key
    ]


def literal_rows(plan: RecordPlan) -> list[list[Any]]:
    """Every literal rows list the op carries: its python plan's literal entries, then
    the lists its data spec holds outside a plan."""
    return [entry["values"] for entry in _literal_entries(plan)] + literal_lists(
        plan.op
    )


def _literal_entries(plan: RecordPlan) -> list[Mapping[str, Any]]:
    """The plan entries that inline literal values a python step reads."""
    entries = data_spec_dict(plan.op).get("plan")
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if _is_literal_entry(entry)]


def _is_literal_entry(entry: Any) -> bool:
    """Whether one plan entry is a literal rows list a python step reads."""
    return (
        isinstance(entry, Mapping)
        and entry.get("kind") == "literal"
        and entry.get("role") != PlanRole.SERVED
        and isinstance(entry.get("values"), list)
    )


def input_nodes(plan: RecordPlan) -> Sequence[str]:
    """The nodes a node reads, in its declared order."""
    return plan.op.dependencies


def _row_versions(
    versions: EffectVersions, *, value_hash: str | None, failed: bool
) -> EffectVersions:
    """An unversioned op's record names its own value digest as its version."""
    if not versions.unversioned:
        return versions
    return EffectVersions(
        unversioned=True,
        value_version=None if failed else value_hash,
    )


def realization(
    plan: RecordPlan,
    node_records: NodeRecords,
    records: Mapping[str, NodeRecords],
    position: int,
    source: RecordSource,
    *,
    unversioned: bool,
) -> RecordRealization:
    """The draw a record used: its per-row seed row, else its op's seed."""
    seed = _seed_at(plan, node_records, records, position)
    if unversioned:
        if plan.column is not None:
            return RecordRealization()
        if seed is not None or plan.op.samples:
            return _draw_unique_to(source, seed)
        return RecordRealization()
    if seed is not None:
        return RecordRealization(seed=seed)
    if plan.op.samples:
        return _draw_unique_to(source)
    return RecordRealization()


def _seed_at(
    plan: RecordPlan,
    node_records: NodeRecords,
    records: Mapping[str, NodeRecords],
    position: int,
) -> int | None:
    """The seed the record at ``position`` was drawn with, if the op binds one; a node-
    bound column is read from that node's records at the same position."""
    seeds = data_spec_dict(plan.op).get("seeds")
    if isinstance(seeds, Mapping):
        node = seeds.get("node")
        if not isinstance(node, str):
            return None
        source = records.get(node)
        if source is None or position >= len(source.items):
            return None
        seed = value_at(
            source.items[position], item_relative_path(seeds.get("path", ""))
        )
        if isinstance(seed, bool) or not isinstance(seed, int):
            return None
        return seed
    if isinstance(seeds, list) and plan.keyed:
        rows = len(node_records.keys or [])
        if len(seeds) != rows:
            raise ValueError(
                f"op '{plan.op_name}' declares {len(seeds)} per-row seed(s) for {rows}"
                " row(s)"
            )
        seed = seeds[position]
        if isinstance(seed, bool) or not isinstance(seed, int):
            return None
        return seed
    return declared_seed(plan.op)


def _draw_unique_to(source: RecordSource, seed: int | None = None) -> RecordRealization:
    """A draw nothing reproduces: it names the production that made it, and keeps the
    seed it was asked for as information only."""
    return RecordRealization(seed=seed, production=f"{source.job}/{source.task_id}")


def resolve_plans(
    runtime_graph: RuntimeGraph,
    order: Sequence[str],
    served: Mapping[str, NodeRecords] | None = None,
    generated: Mapping[str, str] | None = None,
) -> dict[str, RecordPlan]:
    """Resolve every node's plan, deriving a 1:1 node's key from its keyed input in
    dependency order; ``served`` names the records the store answers, so an expand keys
    by its real parent rather than by what is dispatched, and ``generated`` names each
    step a partial run inserted against what it stands for, so a reader keyed by the
    producer it reads through a step resolves as it did before the step existed."""
    names = logical_names(runtime_graph)
    records = {} if served is None else served
    steps = {} if generated is None else generated
    plans: dict[str, RecordPlan] = {}
    for node_id in order:
        op = runtime_graph.nodes[node_id]
        join = join_description(op)
        plans[node_id] = RecordPlan(
            op=op,
            op_name=names.get(node_id, node_id),
            key_path=_key_path(runtime_graph, node_id, plans, records, steps),
            key_paths=[] if join is None else join.by,
            row_key_paths=[] if join is None else join.row_key or [],
            join_inputs=join_input_nodes(op),
            join_attaches=join_attach_nodes(op),
            column=retrieval_key_column(op.data_spec),
            groups_keyed=_mode_of(op) is PythonMode.REDUCE and bool(op.dependencies),
            expand_source=_mode_source(runtime_graph, node_id, plans, records),
            inherits_key=_inherits_input(runtime_graph, node_id, plans, records, steps),
            declared=runtime_graph.record_keys.get(node_id),
            logical_names=names,
        )
    return plans


def _inherits_input(
    runtime_graph: RuntimeGraph,
    node_id: str,
    plans: Mapping[str, RecordPlan],
    records: Mapping[str, NodeRecords],
    generated: Mapping[str, str],
) -> str | None:
    """The one keyed input a node takes its rows' keys from by position."""
    if runtime_graph.record_keys.get(node_id) is not None:
        return None
    op = runtime_graph.nodes[node_id]
    return _one_keyed_input(op, plans, records, generated) if one_to_one(op) else None


def _one_keyed_input(
    op: RuntimeOp,
    plans: Mapping[str, RecordPlan],
    served: Mapping[str, NodeRecords],
    generated: Mapping[str, str],
) -> str | None:
    """The single dependency carrying record keys: the graph's own, or one the store
    serves keyed. A reader naming a generated step takes the key of the node it stands
    for, so a chat reading its rows through a pass-through keys them as its plan does.
    """
    keyed = [
        source
        for node in op.dependencies
        if ((source := generated.get(node, node)) in plans and plans[source].keyed)
        or (source in served and served[source].keyed)
    ]
    return keyed[0] if len(keyed) == 1 else None


def logical_names(runtime_graph: RuntimeGraph) -> dict[str, str]:
    """Each runtime node's op name, so no address or spec digest carries a job id, a
    prefix, a slice suffix or a graph scope."""
    names: dict[str, str] = {}
    for op_name, node_ids in runtime_graph.dsl_to_runtime.items():
        for node_id in node_ids:
            names[node_id] = runtime_graph.op_names.get(node_id, op_name)
    for node_id, name in runtime_graph.op_names.items():
        names.setdefault(node_id, name)
    return names


def _key_path(
    runtime_graph: RuntimeGraph,
    node_id: str,
    plans: Mapping[str, RecordPlan],
    records: Mapping[str, NodeRecords],
    generated: Mapping[str, str],
) -> str | KeyPaths | None:
    """A node's record-key path or paths: the ones its op declares, else the path of the
    single keyed input a 1:1 node reads by position, a served input counting beside the
    graph's own, else ``None`` (whole-op)."""
    declared = runtime_graph.record_keys.get(node_id)
    if declared is not None:
        return declared.path
    op = runtime_graph.nodes[node_id]
    if not one_to_one(op):
        return None
    source = _one_keyed_input(op, plans, records, generated)
    if source is None:
        return None
    if source not in plans or not plans[source].keyed:
        return records[source].paths
    if plans[source].mode in _KEYED_MODES:
        return None
    return plans[source].key_path


_ROW_MODES = frozenset({PythonMode.ROW, PythonMode.PARSE})
"""Lambda modes that emit one output row per input row under ``value``."""

_ONE_TO_ONE_MODES = _ROW_MODES | {PythonMode.ALIGNED, PythonMode.MERGE}
"""Lambda modes that map each input row to exactly one output row."""

_WHOLE_OP_MODES = frozenset(
    {PythonMode.LIST, PythonMode.REDUCE, PythonMode.PAIRS, PythonMode.REGROUP}
)
"""Lambda modes that read or emit a whole op's rows rather than pairing."""


def one_to_one(op: RuntimeOp) -> bool:
    """Whether the op maps each input row to exactly one output row: a lambda whose
    ``row``, ``parse``, ``aligned``, ``merge`` or default mode returns one value per
    input row, and any model op but a list, reduce, pairs or regroup one."""
    mode = _mode_of(op)
    if op.task_type == _LAMBDA_TASK_TYPE:
        return mode is None or mode in _ONE_TO_ONE_MODES
    return mode not in _WHOLE_OP_MODES


def _mode_of(op: RuntimeOp) -> PythonMode | None:
    """A python step's declared mode, or ``None`` for a model op."""
    spec = op.data_spec
    return spec.mode if isinstance(spec, PythonData) else None


def _keyed_input(
    runtime_graph: RuntimeGraph, node_id: str, plans: Mapping[str, RecordPlan]
) -> str | None:
    """The one keyed node a 1:1 node reads; an unplanned dependency is served."""
    op = runtime_graph.nodes[node_id]
    return _one_keyed_input(op, plans, {}, {}) if one_to_one(op) else None


def _mode_source(
    runtime_graph: RuntimeGraph,
    node_id: str,
    plans: Mapping[str, RecordPlan],
    served: Mapping[str, NodeRecords],
) -> str | None:
    """The single keyed parent an expand reads its input rows from."""
    op = runtime_graph.nodes[node_id]
    if _mode_of(op) is not PythonMode.EXPAND:
        return None
    return _one_keyed_input(op, plans, served, {})


def input_values(op: RuntimeOp, node: str) -> Any:
    """The spec side of an input read from a node that produced no stored records (a
    literal, an input op, a node outside the stored graph)."""
    spec = data_spec_dict(op)
    plan = spec.get("plan")
    if isinstance(plan, list):
        for entry in plan:
            if isinstance(entry, Mapping) and entry.get("node") == node:
                return entry.get("values", entry.get("path"))
    for key in ("items", "seeds"):
        value = spec.get(key)
        if isinstance(value, Mapping) and value.get("node") == node:
            return value.get("path")
    return None


def read_back_records(
    runtime_graph: RuntimeGraph,
    node_task_map: Mapping[str, str],
    results: Mapping[str, Any],
) -> dict[str, NodeRecords]:
    """Finished values keyed the way the writer keys the store's own records."""
    order = runtime_graph.topological_order()
    plans = resolve_plans(runtime_graph, order)
    records, _ = _collect_node_records(
        runtime_graph, plans, order, node_task_map, results, None
    )
    return records


def _collect_node_records(
    runtime_graph: RuntimeGraph,
    plans: Mapping[str, RecordPlan],
    order: Sequence[str],
    node_task_map: Mapping[str, str],
    results: Mapping[str, Any],
    served: Mapping[str, NodeRecords] | None,
) -> tuple[dict[str, NodeRecords], dict[str, list[Mapping[str, Any]]]]:
    """Read every finished node's records and items in the order it produced them, and
    the records a reuse plan served, so a keyed node reads a served input's keys."""
    produced: dict[str, list[Any]] = {}
    items_of: dict[str, list[Mapping[str, Any]]] = {}
    for node_id, task_id in node_task_map.items():
        plan = plans.get(node_id)
        response = results.get(task_id)
        if response is None or plan is None:
            continue
        items = _node_items(response)
        items_of[node_id] = items
        produced[node_id] = _record_values(response, plan, items)
    records: dict[str, NodeRecords] = {
        node_id: node_records
        for node_id, node_records in (served or {}).items()
        if node_id not in produced
    }
    for node_id in order:
        values = produced.get(node_id)
        if values is None:
            continue
        plan = plans[node_id]
        records[node_id] = NodeRecords(
            keyed=plan.keyed,
            values=values,
            keys=None,
            paths=plan.key_path,
            items=items_of.get(node_id) or [],
            content=content_addressed(plan.op),
        )
    # A partially served op keeps the store's groups or children beside the ones it
    # computes, and a reader names every one of them by its record, so the store's own
    # entries answer at their positions too.
    for node_id, node_records in (served or {}).items():
        produced_records = records.get(node_id)
        if produced_records is None or node_id not in produced:
            continue
        for entry in node_records.entries:
            produced_records.digests[entry.address.record, entry.address.round] = (
                entry.digest,
                entry.value_digest,
            )
    _keyed_mode_records(runtime_graph, plans, order, items_of, produced, records)
    _inherit_input_keys(order, plans, runtime_graph, records)
    return records, items_of


def _keyed_mode_records(
    runtime_graph: RuntimeGraph,
    plans: Mapping[str, RecordPlan],
    order: Sequence[str],
    items_of: Mapping[str, list[Mapping[str, Any]]],
    produced: Mapping[str, Sequence[Any]],
    records: dict[str, NodeRecords],
) -> None:
    """Key every node's records in dependency order: a whole-op or 1:1 node from its
    rows, an expand child from its parent, a reduce group from its ``by`` value and a
    join row from the first input's row."""
    for node_id in order:
        node_records = records.get(node_id)
        plan = plans[node_id]
        if node_records is None:
            continue
        if plan.mode is PythonMode.EXPAND:
            parent = (
                None if plan.expand_source is None else records.get(plan.expand_source)
            )
            node_records.keys = [
                _child_record_key(item, parent) for item in items_of[node_id]
            ]
            continue
        if plan.mode is PythonMode.JOIN:
            key_paths = join_row_paths(plan)
            node_records.keys = [
                (
                    composite_key(_item_output(item, False), key_paths)
                    if key_paths
                    else None
                )
                for item in items_of[node_id]
            ]
            continue
        if plan.mode is PythonMode.REDUCE:
            groups = _first_input(plan, records)
            node_records.keys = [_group_key(item, groups) for item in items_of[node_id]]
            continue
        node_records.keys = _reuse_keys(items_of.get(node_id, [])) or _node_keys(
            runtime_graph, plans, plan, node_records.values, produced, records
        )
    _key_marked_join_rows(records, plans)


def _child_record_key(
    item: Mapping[str, Any], parent: NodeRecords | None
) -> str | None:
    """One expand child's record key: its parent's key and its index among that parent's
    children, or ``None`` when the parent row carries no key."""
    if parent is None or not parent.lines_up:
        return None
    parent_key = record_key_at(parent.keys, _index_field(item, "parent"))
    if parent_key is None:
        return None
    return child_key(parent_key, _index_field(item, "child"))


def _key_marked_join_rows(
    records: dict[str, NodeRecords],
    plans: Mapping[str, RecordPlan],
) -> None:
    """Give a join's rows without a key the row's own ``by`` values or, failing that,
    the first input's key at its position; a marked output row carries no fields of its
    own but keeps its address. A whole-op first input holds one key for every row it
    feeds, so ``record_key_at`` answers ``None`` past it."""
    for node_id, node_records in records.items():
        plan = plans.get(node_id)
        if (
            plan is None
            or plan.mode is not PythonMode.JOIN
            or node_records.keys is None
        ):
            continue
        first = _first_input(plan, records)
        first_keys = None if first is None else first.keys
        node_records.keys = [
            join_row_key(
                key,
                node_records.values[position],
                join_row_paths(plan),
                None if first_keys is None else record_key_at(first_keys, position),
            )
            for position, key in enumerate(node_records.keys)
        ]


def join_row_paths(plan: RecordPlan) -> list[str]:
    """The paths that address a join's rows: its ``row_key``, else its ``by``."""
    return plan.row_key_paths or plan.key_paths


def join_row_key(
    key: str | None,
    value: Any,
    key_paths: Sequence[str],
    fallback: str | None,
) -> str | None:
    """A join row's key: the one it already has, else its own ``by`` values, else the
    first input's key at its position."""
    if key is not None:
        return key
    found = composite_key(value, key_paths) if key_paths else None
    return found if found is not None else fallback


def _rebuild_aliased_ops(
    order: Sequence[str],
    aliases: Mapping[str, str],
    records: dict[str, NodeRecords],
) -> None:
    """Rebuild a partially served op's records from its merge step's items: one value
    and key per live row, so the op is stored under its own address and a reader names
    it, not the merge step."""
    for merge, op_id in aliases.items():
        node_records = records.get(merge)
        if node_records is None:
            continue
        keys = _reuse_keys(node_records.items)
        if keys is None:
            continue
        records[op_id] = NodeRecords(
            keyed=True,
            values=[_item_output(item, False) for item in node_records.items],
            keys=keys,
            items=list(node_records.items),
        )


def _reuse_keys(items: Sequence[Mapping[str, Any]]) -> list[str | None] | None:
    """The keys a merged partial run's items carry, or ``None`` when the run did not
    merge, so a partial op's records land on the live keys they address."""
    keys = [item.get("key") for item in items]
    if not keys or any(key is None for key in keys):
        return None
    return [str(key) for key in keys]


def _node_keys(
    runtime_graph: RuntimeGraph,
    plans: Mapping[str, RecordPlan],
    plan: RecordPlan,
    values: Sequence[Any],
    produced: Mapping[str, Sequence[Any]],
    records: Mapping[str, NodeRecords],
) -> list[str | None] | None:
    """The key of each record of one node, in row order: its own, else its declared
    input's, else its one keyed input's at the same position."""
    if plan.column is not None:
        return [
            None if value.get(plan.column) is None else key_text(value[plan.column])
            for value in values
        ]
    own = (
        None
        if plan.key_path is None
        else [composite_key(value, plan.key_path) for value in values]
    )
    declared = runtime_graph.record_keys.get(plan.op.node_id)
    if declared is not None and declared.node != plan.op.node_id:
        if one_to_one(plan.op):
            source = _declared_keys(plan, declared, len(values), produced, records)
            if source is not None:
                return [
                    source[position] if key is None and position < len(source) else key
                    for position, key in enumerate(own or [None] * len(values))
                ]
        return own
    if own is not None:
        return _own_keys(own, plan, records)
    inherited = None if plan.inherits_key is None else records.get(plan.inherits_key)
    if inherited is None or inherited.keys is None or not inherited.lines_up:
        return None
    if len(inherited.keys) != len(values):
        return None
    return [record_key_at(inherited.keys, position) for position in range(len(values))]


def _own_keys(
    own: list[str | None], plan: RecordPlan, records: Mapping[str, NodeRecords]
) -> list[str | None]:
    """A 1:1 node's own keys, each None taken from its keyed input at the same position
    when the counts match."""
    inherited = None if plan.inherits_key is None else records.get(plan.inherits_key)
    if inherited is None or inherited.keys is None or not inherited.lines_up:
        return own
    if len(inherited.keys) != len(own):
        return own
    return [
        inherited.keys[position] if key is None else key
        for position, key in enumerate(own)
    ]


def _declared_keys(
    plan: RecordPlan,
    declared: RecordKey,
    count: int,
    produced: Mapping[str, Sequence[Any]],
    records: Mapping[str, NodeRecords],
) -> Sequence[str | None] | None:
    """The key each row of a declared input carries, read from its rows: the value at
    the declared path in the rows it produced, in the values a reuse plan served for it,
    or in its literal rows."""
    rows = produced.get(declared.node)
    if rows is not None:
        return [composite_key(row, declared.path) for row in rows]
    served = records.get(declared.node)
    if served is not None and served.lines_up:
        return served_declared_keys(
            declared.path, served.paths, served.keys, served.values
        )
    literal = _declared_rows(plan, declared.path, count)
    return (
        None
        if literal is None
        else [composite_key(row, declared.path) for row in literal]
    )


def served_declared_keys(
    declared: str | Sequence[str],
    paths: str | Sequence[str] | None,
    keys: Sequence[str | None] | None,
    values: Sequence[Any],
) -> Sequence[str | None]:
    """The key each record a served node answers carries at the path its reader
    declares: the node's own keys where that path is their path, one component of each
    key where it names one of a several-path key's paths, and its values' key at that
    path otherwise."""
    parts = (paths,) if isinstance(paths, str) else (paths or ())
    wanted = (declared,) if isinstance(declared, str) else declared
    if not declared or tuple(wanted) == tuple(parts):
        return keys or []
    if isinstance(declared, str) and declared in parts:
        part = parts.index(declared)
        return [
            key if key is None else key_text(json.loads(key)[part])
            for key in keys or []
        ]
    return [composite_key(value, declared) for value in values]


def _declared_rows(
    plan: RecordPlan, path: str | KeyPaths, count: int
) -> Sequence[Any] | None:
    """The literal list the op carries for a declared input, when exactly one of its
    lists holds ``count`` rows that all carry a key at ``path``."""
    matching = [
        rows
        for rows in literal_rows(plan)
        if len(rows) == count
        and all(composite_key(row, path) is not None for row in rows)
    ]
    return matching[0] if len(matching) == 1 else None


def _table_rows(table: Any) -> list[dict[str, Any]]:
    """A serialized column table as one row object per index, in index order."""
    found = serialized_table(table)
    return [] if found is None else table_rows(found)


def _inherit_input_keys(
    order: Sequence[str],
    plans: Mapping[str, RecordPlan],
    runtime_graph: RuntimeGraph,
    records: dict[str, NodeRecords],
) -> None:
    """Give a failed row its input row's key: a marker carries no key of its own, and
    every other row is already keyed in ``_node_keys``."""
    for node_id in order:
        node_records = records.get(node_id)
        source = _keyed_input(runtime_graph, node_id, plans)
        if node_records is None or node_records.keys is None or source is None:
            continue
        inherited = records.get(source)
        if inherited is None or inherited.keys is None or not inherited.lines_up:
            continue
        if len(inherited.keys) != len(node_records.keys):
            continue
        node_keys = list(node_records.keys)
        for position, key in enumerate(node_keys):
            value = node_records.values[position]
            marker = is_marker(value) or is_marker(decoded(value))
            if key is None and marker:
                node_keys[position] = inherited.keys[position]
        node_records.keys = node_keys


def _record_values(
    response: Any, plan: RecordPlan, items: Sequence[Mapping[str, Any]]
) -> list[Any]:
    """The values one task produced, in order, under ``items``: one output per item, a
    retrieval's rows, a rowwise API task's grouped rows, or a local rowwise model task's
    per-row outputs grouped into one item."""
    if plan.column is not None:
        return [row for item in items for row in _table_rows(item.get("table"))]
    typed = typed_row_step(plan.op)
    grouped = grouped_local_chat(plan.op)
    values: list[Any] = []
    for item in items:
        rows = item.get("rows")
        if isinstance(rows, list):
            values.extend(_row_value(row) for row in rows)
        elif grouped and isinstance(item.get("output"), list):
            values.extend(item["output"])
        else:
            values.append(_item_output(item, typed))
    return values


def _row_value(row: Any) -> Any:
    """The value one grouped API row stands for: its message content (even when null),
    else its text, else the row itself."""
    if not isinstance(row, Mapping):
        return row
    message = None
    try:
        message = row["json"]["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        message = None
    if isinstance(message, Mapping):
        return message.get("content")
    text = row.get("text")
    return row if text is None else text


def typed_row_step(op: RuntimeOp) -> bool:
    """Whether ``op`` emits one item per row with the typed value under ``value``."""
    spec = op.data_spec
    return (
        op.task_type == _LAMBDA_TASK_TYPE
        and isinstance(spec, PythonData)
        and (spec.mode is None or spec.mode in _ROW_MODES)
    )


def grouped_local_chat(op: RuntimeOp) -> bool:
    """Whether ``op`` is a local rowwise chat that groups every row's reply into one
    item."""
    return op.task_type == "inference" and isinstance(op.data_spec, DataFrame)


def _item_output(item: Any, typed: bool) -> Any:
    """The record value an item carries: a row step's typed value, else its output."""
    if typed and isinstance(item, Mapping) and "value" in item:
        return item["value"]
    if isinstance(item, Mapping) and "output" in item:
        return item["output"]
    return item


def read_index(storage: JobStorage, job_id: str) -> RecordIndex | None:
    """A job's record index, or ``None`` when the job wrote no records."""
    try:
        body, _ = storage.load_blob(index_object_name(job_id))
    except ArchiveNotFound:
        return None
    return RecordIndex.from_body(body)


def read_entry(storage: JobStorage, digest: str) -> RecordEntry | None:
    """An entry object, trusted only when its recorded digest equals its key."""
    try:
        body, _ = storage.load_blob(entry_object_name(digest))
    except ArchiveNotFound:
        return None
    entry = RecordEntry.from_body(body)
    return entry if entry.digest == digest else None


def lineage(
    storage: JobStorage,
    *,
    index: RecordIndex,
    op: str,
    record: str | None,
    round_number: int,
) -> list[RecordEntry]:
    """A record's chain: itself, then each input digest it names, level by level, in
    their defined order."""
    found = index.find(op=op, record=record, round_number=round_number)
    chain: list[RecordEntry] = []
    seen: set[str] = set()

    def visit(digest: str) -> None:
        if digest in seen:
            return
        seen.add(digest)
        entry = read_entry(storage, digest)
        if entry is None:
            return
        chain.append(entry)
        for parent in entry.input_digests:
            visit(parent)

    for entry in found:
        visit(entry.digest)
    return chain
