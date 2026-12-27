"""Python steps that share one task in the physical plan of one dispatch."""

from collections.abc import Iterable, Mapping, Sequence, Set
from typing import Any

from lumilake_server.data_specs import PYTHON_TASK_TYPE, PythonData
from lumilake_server.runtime.runtime_graph.base import iter_runtime_refs
from lumilake_server.runtime.runtime_graph.graph import RuntimeGraph


def _reads(graph: RuntimeGraph, node_id: str) -> set[str]:
    op = graph.nodes[node_id]
    reads = set(op.dependencies) | set(iter_runtime_refs(op))
    return {ref for ref in reads if ref in graph.nodes}


def _consumers(
    order: Sequence[str], reads: Mapping[str, set[str]]
) -> dict[str, set[str]]:
    consumers: dict[str, set[str]] = {node_id: set() for node_id in order}
    for consumer in order:
        for ref in reads[consumer]:
            consumers[ref].add(consumer)
    return consumers


def _exits(
    members: Iterable[str], consumers: Mapping[str, set[str]], outputs: Set[str]
) -> set[str]:
    """The members read outside the group, or named as job outputs."""
    inside = set(members)
    return {m for m in inside if m in outputs or consumers[m] - inside}


def _worker(node_id: str, candidates: Mapping[str, Sequence[str]]) -> str | None:
    workers = candidates.get(node_id, ())
    return workers[0] if len(workers) == 1 else None


def _need(
    order: Sequence[str], reads: Mapping[str, set[str]], fusable: Set[str]
) -> dict[str, set[str]]:
    """For each node, its descendants among the steps that can never join a group."""
    need: dict[str, set[str]] = {node_id: set() for node_id in order}
    for consumer in reversed(order):
        passed = need[consumer] if consumer in fusable else need[consumer] | {consumer}
        for ref in reads[consumer]:
            need[ref] |= passed
    return need


def _returns(
    members: Set[str],
    consumers: Mapping[str, set[str]],
    group_of: Mapping[str, frozenset[str]],
) -> bool:
    """Whether a path leaves ``members`` and comes back, each group being one node."""
    stack = [c for member in members for c in consumers[member] if c not in members]
    seen: set[str] = set()
    while stack:
        node_id = stack.pop()
        if node_id in members:
            return True
        if node_id in seen:
            continue
        for member in group_of.get(node_id, frozenset({node_id})):
            seen.add(member)
            stack.extend(consumers[member])
    return False


def group_python_steps(
    graph: RuntimeGraph,
    candidates: Mapping[str, Sequence[str]] | None,
    cpu_ids: Set[str] = frozenset(),
) -> list[tuple[str, ...]]:
    """The groups of python steps that run as one task, members in node order."""
    # A node assigned to several workers is an explicit shard.
    if candidates is None or any(len(workers) > 1 for workers in candidates.values()):
        return []

    order = graph.node_order
    position = {node_id: index for index, node_id in enumerate(order)}
    specs: dict[str, PythonData] = {}
    for node_id in order:
        op = graph.nodes[node_id]
        spec = op.data_spec
        if (
            op.task_type == PYTHON_TASK_TYPE
            and isinstance(spec, PythonData)
            and not spec.model_extra
            and op.condition is None
            and not op.skip_when_all_inputs_empty
            and spec.timeout_omitted
            and not spec.cache
            and _worker(node_id, candidates) is not None
        ):
            specs[node_id] = spec
    reads = {node_id: _reads(graph, node_id) for node_id in order}
    consumers = _consumers(order, reads)
    outputs = set(graph.output_node_map)
    condition_sources = {
        op.condition["node"] for op in graph.nodes.values() if op.condition is not None
    }
    # A router partition step is a list Lambda whose generated function runs as a
    # member; its branch steps project the partition and stay with their readers.
    for node_id in order:
        op = graph.nodes[node_id]
        spec = op.data_spec
        if (
            op.task_type == PYTHON_TASK_TYPE
            and isinstance(spec, PythonData)
            and spec.partition
            and op.condition is None
            and not op.skip_when_all_inputs_empty
            and not spec.cache
            and _worker(node_id, candidates) is not None
        ):
            specs[node_id] = spec
    need = _need(order, reads, specs.keys())

    def placement(node_id: str) -> tuple[Any, ...]:
        spec = specs[node_id]
        worker = _worker(node_id, candidates)
        if worker in cpu_ids and spec.gpu is None:
            worker = None
        gpu = None if spec.gpu is None else spec.gpu.model_dump_json()
        return (frozenset(need[node_id]), worker, spec.image, spec.memory_mb, gpu)

    def keeps_condition_source(members: Set[str]) -> bool:
        """A condition reads a task's own result, so its source leaves a group alone."""
        sources = members & condition_sources
        if not sources:
            return True
        last = max(members, key=position.__getitem__)
        return sources == {last} and _exits(members, consumers, outputs) <= {last}

    group_of: dict[str, frozenset[str]] = {}
    for node_id in specs:
        group_of[node_id] = frozenset({node_id})
    for node_id in specs:
        key = placement(node_id)
        for parent in sorted(reads[node_id], key=position.__getitem__):
            if parent not in specs or placement(parent) != key:
                continue
            merged = group_of[parent] | group_of[node_id]
            if _returns(merged, consumers, group_of):
                continue
            if not keeps_condition_source(merged):
                continue
            for member in merged:
                group_of[member] = merged
    groups = {
        tuple(sorted(members, key=position.__getitem__))
        for members in group_of.values()
        if len(members) > 1
    }
    return sorted(groups, key=lambda members: position[members[0]])


def member_reads(
    graph: RuntimeGraph, groups: Iterable[tuple[str, ...]]
) -> dict[str, tuple[str, str]]:
    """Where to read each step whose task returns several results.

    A task returns its last member's result as it stands unless some other member
    is read outside it. In that case it returns every such member's result under a
    key, and this maps the member to ``(task node, key)``.
    """
    reads = {node_id: _reads(graph, node_id) for node_id in graph.node_order}
    consumers = _consumers(graph.node_order, reads)
    outputs = set(graph.output_node_map)
    found: dict[str, tuple[str, str]] = {}
    for members in groups:
        exits = _exits(members, consumers, outputs)
        read_outside = [member for member in members if member in exits]
        if read_outside and read_outside != [members[-1]]:
            for index, member in enumerate(read_outside):
                found[member] = (members[-1], f"m{index}")
    return found
