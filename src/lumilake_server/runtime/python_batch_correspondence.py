"""Cross-question correspondence of canonical python tasks in one dispatch."""

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lumilake_server.data_specs import PYTHON_TASK_TYPE, ColumnPlanEntry, PythonData
from lumilake_server.runtime.optimizer.base import _normalize_label_tokens
from lumilake_server.runtime.runtime_graph.base import _RuntimeGraphBuilderBase
from lumilake_server.runtime.runtime_graph.graph import RuntimeGraph


@dataclass(frozen=True, slots=True)
class PartOwner:
    """One workflow slice's request partition and template identity."""

    request_id: str
    template_hash: str
    chain_id: str | None = None
    chain_round: int = 0


@dataclass(frozen=True, slots=True)
class StructuralGroup:
    """Canonical nodes of one dispatch that correspond across questions."""

    key: tuple[Any, ...]
    part: PartOwner
    members: tuple[str, ...]


def _token(value: Any) -> str:
    return repr(_normalize_label_tokens(value))


def _plan_roles(plan: Sequence[ColumnPlanEntry], parent_slot: Mapping[str, int]) -> str:
    entries = [
        (
            (
                ("stage", parent_slot.get(entry.node, -1))
                if entry.kind.value == "stage" and entry.node is not None
                else ("literal", entry.file is not None, entry.values is not None)
            ),
            entry.path,
            entry.role,
            entry.flatten,
            entry.grouped,
            entry.whole,
            entry.label,
        )
        for entry in plan
    ]
    return _token(entries)


def _python_shape(spec: PythonData, parent_slot: Mapping[str, int]) -> tuple[str, ...]:
    dump = spec.model_dump(exclude_none=True, exclude={"plan", "join", "code"})
    join = ""
    if spec.join is not None:
        raw = spec.join.model_dump(exclude_none=True)
        raw["node"] = parent_slot.get(raw["node"], -1)
        join = _token(raw)
    return (
        _token(dump),
        _token(str(spec.code)),
        _plan_roles(spec.plan, parent_slot),
        join,
    )


def build_structural_groups(
    graph: RuntimeGraph,
    owners: Mapping[str, PartOwner],
    node_owners: Mapping[str, Sequence[str]],
) -> list[StructuralGroup]:
    """Group canonical python nodes by structure and request partition.

    ``owners`` maps each pre-dedup workflow-slice key to its request partition;
    ``node_owners`` maps each canonical node id to the slice keys that produced
    it. Nodes with missing or mixed partitions are left out, and a signature
    repeated inside one slice keeps each of its nodes alone. The correspondence
    lives only in this call's result.
    """
    reads = {
        node_id: tuple(
            ref
            for ref in graph.node_order
            if ref
            in (
                set(graph.nodes[node_id].dependencies)
                | set(_RuntimeGraphBuilderBase._iter_runtime_refs(graph.nodes[node_id]))
            )
        )
        for node_id in graph.node_order
    }
    signatures: dict[str, str] = {}
    for node_id in graph.topological_order():
        op = graph.nodes[node_id]
        parents = reads[node_id]
        base: tuple[Any, ...] = (
            op.task_type,
            op.backend,
            op.model,
            _token(op.model_spec),
            _token(op.inference_spec),
            _token(op.api_spec),
            op.condition is not None,
            _token(op.output_enforcement),
            op.skip_when_all_inputs_empty,
            op.samples,
        )
        if isinstance(op.data_spec, PythonData):
            base = (
                *base,
                *_python_shape(
                    op.data_spec,
                    {parent: idx for idx, parent in enumerate(parents)},
                ),
            )
        signatures[node_id] = hashlib.sha256(
            repr((base, tuple(signatures[p] for p in parents))).encode("utf-8")
        ).hexdigest()

    def part_of(node_id: str) -> tuple[PartOwner | None, tuple[str, ...]]:
        all_keys = tuple(node_owners.get(node_id, ()))
        keys = tuple(k for k in all_keys if k in owners)
        if not keys or len(keys) != len(all_keys):
            return None, keys
        parts = {owners[k] for k in keys}
        return (next(iter(parts)) if len(parts) == 1 else None), keys

    per_sig: dict[tuple[PartOwner, str], list[str]] = defaultdict(list)
    keys_of: dict[str, tuple[str, ...]] = {}
    for node_id in graph.node_order:
        op = graph.nodes[node_id]
        if op.task_type != PYTHON_TASK_TYPE or type(op.data_spec) is not PythonData:
            continue
        if op.data_spec.model_extra:
            continue
        part, keys = part_of(node_id)
        if part is None:
            continue
        per_sig[(part, signatures[node_id])].append(node_id)
        keys_of[node_id] = keys

    groups: dict[tuple[Any, ...], StructuralGroup] = {}
    for key, members in per_sig.items():
        hits: dict[str, int] = defaultdict(int)
        for node_id in members:
            for slice_key in keys_of[node_id]:
                hits[slice_key] += 1
        if any(count > 1 for count in hits.values()):
            for idx, node_id in enumerate(members):
                out_key: tuple[Any, ...] = (*key, "ambiguous", idx)
                groups[out_key] = StructuralGroup(
                    key=out_key, part=key[0], members=(node_id,)
                )
        else:
            groups[key] = StructuralGroup(key=key, part=key[0], members=tuple(members))
    return [groups[key] for key in sorted(groups, key=repr)]
