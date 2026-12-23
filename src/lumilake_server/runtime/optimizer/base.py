"""Base optimizer class for Lumilake runtime supporting multiple implementations."""

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from lumilake.log import Logger, LogLevel, init_child_logger
from lumilake_hook import DataProfileResultRow, Schedule, WorkerProfile
from lumilake_server.data_specs import PythonData, remap_model, remap_node_dict
from lumilake_server.runtime.optimizer.process import schedule_in_process
from lumilake_server.runtime.runtime_graph import (
    RuntimeGraph,
    chunk_group_parent,
    merge_runtime_graphs,
)
from lumilake_server.runtime.runtime_ops import RuntimeOp

__all__ = ["BaseOptimizer", "Schedule"]


def _stable_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _normalize_label_tokens(value: object) -> object:
    labels: set[str] = set()

    def collect(node: object) -> None:
        if isinstance(node, dict):
            for key, item in node.items():
                if key == "label" and isinstance(item, str):
                    labels.add(item)
                collect(item)
        elif isinstance(node, (list, tuple)):
            for item in node:
                collect(item)

    collect(value)
    if not labels:
        return value

    sorted_labels = sorted(labels)
    label_map = {label: f"__lbl{idx}__" for idx, label in enumerate(sorted_labels)}
    replacement_pairs = sorted(
        label_map.items(),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )

    def replace(node: object) -> object:
        if isinstance(node, dict):
            updated: dict[str, object] = {}
            for key, item in node.items():
                if key == "label" and isinstance(item, str):
                    updated[key] = label_map.get(item, item)
                else:
                    updated[key] = replace(item)
            return updated
        if isinstance(node, list):
            return [replace(item) for item in node]
        if isinstance(node, tuple):
            return tuple(replace(item) for item in node)
        if isinstance(node, str):
            normalized = node
            for old, new in replacement_pairs:
                normalized = normalized.replace(old, new)
            return normalized
        return node

    return replace(value)


def _normalize_spec_for_signature(
    spec: dict[str, Any], mapping: dict[str, str]
) -> dict[str, Any]:
    remapped = remap_node_dict(spec, mapping)
    normalized = _normalize_label_tokens(remapped)
    if not isinstance(normalized, dict):
        raise TypeError("Expected dict after normalizing runtime spec")
    return normalized


def _runtime_signature(op: RuntimeOp, mapping: dict[str, str]) -> tuple[object, ...]:
    # ``timeout_omitted`` records how the timeout was written, not what the
    # step does, so it must not keep a dedupable pair apart.
    normalized_data_spec = _normalize_spec_for_signature(
        op.data_spec.model_dump(exclude_none=True, exclude={"timeout_omitted"}),
        mapping,
    )
    normalized_model_spec = _normalize_spec_for_signature(op.model_spec, mapping)
    normalized_inference_spec = _normalize_spec_for_signature(
        op.inference_spec, mapping
    )
    normalized_api_spec = _normalize_spec_for_signature(op.api_spec, mapping)
    normalized_output_spec = (
        _normalize_spec_for_signature(op.output_spec, mapping)
        if op.output_spec is not None
        else None
    )
    normalized_dependencies = tuple(mapping.get(dep, dep) for dep in op.dependencies)
    return (
        op.task_type,
        op.backend,
        op.model,
        _stable_json(normalized_data_spec),
        _stable_json(normalized_model_spec),
        _stable_json(normalized_inference_spec),
        _stable_json(normalized_api_spec),
        (
            _stable_json(normalized_output_spec)
            if normalized_output_spec is not None
            else None
        ),
        normalized_dependencies,
        _stable_json(op.condition) if op.condition is not None else None,
        (
            _stable_json(op.output_enforcement)
            if op.output_enforcement is not None
            else None
        ),
    )


def _dedupe_scope(
    op: RuntimeOp, owners: tuple[tuple[str, str], ...] | None
) -> tuple[Any, ...] | None:
    """The per-node part of the dedupe key, or ``None`` when the node must not
    be merged. A node that samples merges only with the copies of its own
    logical op, ``owners``: one ``(workflow, op id)`` pair per copy."""
    if not op.samples:
        return ("pure",)
    if not owners:
        return None
    return ("sampled", *owners)


def _logical_ops(
    graphs: dict[str, RuntimeGraph],
) -> dict[str, tuple[tuple[str, str], ...]]:
    """Map each runtime node to its ``(workflow, op id)`` owners. Read from the
    per-group graphs, before ``merge_runtime_graphs`` folds their
    ``dsl_to_runtime`` by bare op id."""
    owners: dict[str, list[tuple[str, str]]] = {}
    for group_name, graph in graphs.items():
        scope = chunk_group_parent(group_name)
        for op_id, runtime_ids in graph.dsl_to_runtime.items():
            for runtime_id in runtime_ids:
                entry = (scope, op_id)
                pairs = owners.setdefault(runtime_id, [])
                if entry not in pairs:
                    pairs.append(entry)
    return {node_id: tuple(sorted(pairs)) for node_id, pairs in owners.items()}


def _dedupe_ordered(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def _dedupe_runtime_graph(
    graph: RuntimeGraph,
    logical_ops: dict[str, tuple[tuple[str, str], ...]],
) -> tuple[RuntimeGraph, dict[str, str]]:
    """Merge identical runtime ops with identical dependencies (non-output nodes).

    ``logical_ops`` maps a runtime node to the ``(workflow, op id)`` pairs it
    was built from, which ``_dedupe_scope`` needs.

    Returns the deduplicated graph and the ``node_id -> canonical node_id``
    mapping (identity for nodes that were not deduplicated).
    """
    output_nodes = set(graph.output_node_map)
    canonical_by_signature: dict[tuple[object, ...], str] = {}
    mapping: dict[str, str] = {}

    for node_id in graph.topological_order():
        if node_id in output_nodes:
            mapping[node_id] = node_id
            continue
        op = graph.nodes[node_id]
        scope = _dedupe_scope(op, logical_ops.get(node_id))
        if scope is None:
            mapping[node_id] = node_id
            continue
        signature = (*scope, *_runtime_signature(op, mapping))
        canonical = canonical_by_signature.get(signature)
        if canonical is None:
            canonical_by_signature[signature] = node_id
            mapping[node_id] = node_id
        else:
            mapping[node_id] = canonical

    if all(node_id == mapped for node_id, mapped in mapping.items()):
        return graph, mapping

    explicit_timeout: set[str] = set()
    for node_id in graph.node_order:
        spec = graph.nodes[node_id].data_spec
        if isinstance(spec, PythonData) and not spec.timeout_omitted:
            explicit_timeout.add(mapping[node_id])

    new_nodes: dict[str, RuntimeOp] = {}
    new_order: list[str] = []
    for node_id in graph.node_order:
        canonical = mapping[node_id]
        if canonical in new_nodes:
            continue
        op = graph.nodes[canonical]
        remapped_deps = [mapping.get(dep, dep) for dep in op.dependencies]
        data_spec = remap_model(op.data_spec, mapping)
        if isinstance(data_spec, PythonData) and canonical in explicit_timeout:
            data_spec = data_spec.model_copy(update={"timeout_omitted": False})
        new_nodes[canonical] = op.model_copy(
            update=dict(
                node_id=canonical,
                data_spec=data_spec,
                model_spec=remap_node_dict(op.model_spec, mapping),
                inference_spec=remap_node_dict(op.inference_spec, mapping),
                api_spec=remap_node_dict(op.api_spec, mapping),
                dependencies=tuple(_dedupe_ordered(remapped_deps)),
                output_spec=(
                    remap_node_dict(op.output_spec, mapping)
                    if op.output_spec is not None
                    else None
                ),
                condition=(
                    remap_node_dict(op.condition, mapping)
                    if op.condition is not None
                    else None
                ),
            )
        )
        new_order.append(canonical)

    new_output_node_map = {
        mapping[node_id]: output_name
        for node_id, output_name in graph.output_node_map.items()
    }
    new_output_paths = {
        mapping[node_id]: path for node_id, path in graph.output_paths.items()
    }
    new_dsl_to_runtime = {
        op_id: _dedupe_ordered([mapping.get(rid, rid) for rid in runtime_ids])
        for op_id, runtime_ids in graph.dsl_to_runtime.items()
    }

    return (
        RuntimeGraph(
            nodes=new_nodes,
            node_order=new_order,
            output_node_map=new_output_node_map,
            output_paths=new_output_paths,
            dsl_to_runtime=new_dsl_to_runtime,
        ),
        mapping,
    )


class BaseOptimizer(ABC):
    """Abstract base class for Lumilake optimizers."""

    def __init__(
        self,
        logger: Logger | None = None,
        log_level: LogLevel | None = None,
    ) -> None:
        self.logger: Logger = init_child_logger(
            f"Optimizer.{self.__class__.__name__}", logger, log_level
        )
        self._registry_type: str = ""

    def bind_optimizer_type(self, optimizer_type: str) -> None:
        self._registry_type = optimizer_type

    @abstractmethod
    def generate_schedule(
        self,
        graph: RuntimeGraph,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        """Generate execution schedule for operations in the batch.

        Parameters
        ----------
        graph : RuntimeGraph
            Runtime graph in the batch
        worker_names : list[str]
            Workers selected for this batch.
        worker_profiles : Mapping[str, WorkerProfile]
            Worker placement facts keyed by worker id.
        data_profile_results : Mapping[str, Sequence[DataProfileResultRow]], optional
            Data profile outputs keyed by "data_profile::<node_id>::<query_name>".

        Returns
        -------
        Schedule
            Worker assignment mapping.
        """
        raise NotImplementedError

    async def generate_schedule_async(
        self,
        graph: RuntimeGraph,
        worker_names: list[str],
        worker_profiles: Mapping[str, WorkerProfile],
        data_profile_results: (
            Mapping[str, Sequence[DataProfileResultRow]] | None
        ) = None,
    ) -> Schedule:
        """Run ``generate_schedule`` of this optimizer type in the warm
        optimizer process. Subclasses that run elsewhere override this."""
        if not self._registry_type:
            raise RuntimeError(
                f"optimizer {type(self).__name__} has no registered type name"
            )
        return await schedule_in_process(
            self._registry_type,
            graph,
            worker_names,
            worker_profiles,
            data_profile_results,
        )

    def optimize_graphs(
        self,
        graphs: dict[str, RuntimeGraph],
    ) -> tuple[RuntimeGraph, dict[str, tuple[str, str]], dict[str, str]]:
        """Optimize and merge runtime graphs prior to scheduling.

        Returns the merged, deduplicated graph, the output mapping, and the
        dedup ``node_id -> canonical node_id`` mapping (identity for nodes
        that were not deduplicated)."""
        logical_ops = _logical_ops(graphs)
        merged_graph, output_mapping = merge_runtime_graphs(graphs)
        optimized_graph, dedup_mapping = _dedupe_runtime_graph(
            merged_graph, logical_ops
        )
        return optimized_graph, output_mapping, dedup_mapping
