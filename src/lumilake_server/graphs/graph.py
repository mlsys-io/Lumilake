import graphlib
from collections import defaultdict
from collections.abc import Iterable
from typing import Any, Self, TypeVar, overload

from lumilake_server.graphs.build import build_op
from lumilake_server.ops import InputOp, Op, OutputOp
from lumilake_server.ops.entries import OpEntry
from lumilake_server.parser.common import ParsedGraph
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.utils.graph import topological_sort

OpType = TypeVar("OpType", bound=Op)
type Compiled = CompiledGraph


class Graph:
    def __init__(
        self,
        graph: dict[str, Op],
        row_repeats: dict[str, RowRepeatPlan] | None = None,
    ) -> None:
        self._graph = graph
        self._row_repeats: dict[str, RowRepeatPlan] = (
            {} if row_repeats is None else dict(row_repeats)
        )

        # Build input and output op mappings.
        self._input_ops: dict[str, InputOp] = {}
        self._output_ops: dict[str, OutputOp] = {}
        for op in self._graph.values():
            if isinstance(op, InputOp):
                if op.spec.name in self._input_ops:
                    raise ValueError(f"Duplicate input name: {op.spec.name}")
                self._input_ops[op.spec.name] = op
            elif isinstance(op, OutputOp):
                if op.spec.name in self._output_ops:
                    raise ValueError(f"Duplicate output name: {op.spec.name}")
                self._output_ops[op.spec.name] = op

        # Sort the graph in topological order.
        self.topological_sort()

    def as_dict(self) -> dict[str, Op]:
        """Mapping from op ID to op"""
        return self._graph

    @property
    def row_repeats(self) -> dict[str, RowRepeatPlan]:
        """The keyed row-repeat plans of the graph, keyed by plan id."""
        return self._row_repeats

    @property
    def input_ops(self) -> dict[str, InputOp]:
        """Mapping from input name to input op"""
        return self._input_ops

    @property
    def output_ops(self) -> dict[str, OutputOp]:
        """Mapping from output name to output op"""
        return self._output_ops

    @overload
    def iter_ops(self, op_type: None = None) -> Iterable[Op]: ...

    @overload
    def iter_ops(self, op_type: type[OpType]) -> Iterable[OpType]: ...

    def iter_ops(self, op_type: type[Op] | None = None) -> Iterable[Op]:
        """Iterates over all ops in the graph in topological order"""
        if op_type is None:
            return self._graph.values()
        return (op for op in self._graph.values() if isinstance(op, op_type))

    @property
    def node_count(self) -> int:
        return len(self._graph)

    def compile(self, *_, **inputs: list[str]) -> Compiled:
        # Check input length
        if len(inputs) != len(self._input_ops):
            raise ValueError(
                f"Expected {len(self._input_ops)} inputs but got {len(inputs)}"
            )

        # Check all inputs are present
        for name in self._input_ops:
            if name not in inputs:
                raise ValueError(f"Missing input: {name}")

        # Check all inputs are lists of strings
        for name, value in inputs.items():
            if not isinstance(value, list):
                raise ValueError(f"Input {name} is not a list")
            for v in value:
                if not isinstance(v, str):
                    raise ValueError(f"Input {name} contains a non-string value")

        return CompiledGraph(self, inputs, self._row_repeats)

    def serialize(self) -> dict[str, Any]:
        serialized_graph = {op_id: op.serialize() for op_id, op in self._graph.items()}
        return serialized_graph

    @classmethod
    def from_ops(
        cls,
        ops: list[OutputOp],
        row_repeats: dict[str, RowRepeatPlan] | None = None,
    ) -> Self:
        graph: dict[str, Op] = {}
        for op in ops:
            op.traverse_graph(graph)
        return cls(graph, row_repeats)

    @classmethod
    def from_entries(cls, parsed: ParsedGraph) -> Self:
        """Build the graph from its typed ops, each after the ops it reads."""
        graph: dict[str, Op] = {}
        for entry in _in_dependency_order(parsed.ops):
            op = build_op(entry, graph)
            op.id = entry.id
            op.set_looping(entry.max_iter is not None, entry.max_iter)
            graph[op.id] = op
        return cls(graph, parsed.row_repeats)

    def copy(self, new_ids: bool = True) -> Self:
        node_map = {op: op.copy(new_ids) for op in self.iter_ops()}

        # Update op dependencies
        output_ops: list[OutputOp] = []
        for new_op in node_map.values():
            new_op.inputs = [node_map[inp] for inp in new_op.inputs]
            if isinstance(new_op, OutputOp):
                output_ops.append(new_op)

        id_map = {old.id: new.id for old, new in node_map.items()}
        copied_plans = {
            plan_id: _remap_plan_nodes(plan, id_map)
            for plan_id, plan in self._row_repeats.items()
        }
        return type(self).from_ops(output_ops, copied_plans)

    def dependencies(self) -> dict[Op, set[Op]]:
        """Returns a dependency mapping from op to a set of dependent ops"""
        dependencies: defaultdict[Op, set[Op]] = defaultdict(set)
        for op in self._graph.values():
            for dep in op.inputs:
                dependencies[dep].add(op)
        return dict(dependencies)

    def topological_sort(self) -> None:
        dependencies: defaultdict[Op, set[Op]] = defaultdict(set)
        for op in self._graph.values():
            for dep in op.inputs:
                dependencies[dep].add(op)
        sorted_ops = topological_sort(dict(dependencies))
        self._graph = {op.id: op for op in sorted_ops}


class CompiledGraph:
    def __init__(
        self,
        graph: Graph,
        inputs: dict[str, list[str]],
        row_repeats: dict[str, RowRepeatPlan] | None = None,
    ) -> None:
        self.graph = graph
        self.inputs = inputs
        self.row_repeats: dict[str, RowRepeatPlan] = (
            dict(graph.row_repeats)
            if row_repeats is None
            else {plan_id: plan.model_copy() for plan_id, plan in row_repeats.items()}
        )

        self._coalesce_rewrite_hits: dict[str, int] | None = None
        self._coalesce_rewrite_skipped: bool | None = None

    def copy(self, new_ids: bool = True) -> Self:
        """Creates a deep copy of the compiled graph"""
        copied = type(self)(self.graph.copy(new_ids), self.inputs.copy())
        copied._coalesce_rewrite_hits = (
            dict(self._coalesce_rewrite_hits)
            if isinstance(self._coalesce_rewrite_hits, dict)
            else None
        )
        copied._coalesce_rewrite_skipped = self._coalesce_rewrite_skipped
        return copied

    def serialize(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "graph": self.graph.serialize(),
            "inputs": self.inputs,
        }
        if self.row_repeats:
            payload["row_repeats"] = {
                plan_id: plan.model_dump(mode="json")
                for plan_id, plan in self.row_repeats.items()
            }
        return payload

    def template_payload(self) -> dict[str, Any]:
        """The template payload this compiled graph hashes for its preview slices."""
        payload: dict[str, Any] = {"graph": self.graph.serialize()}
        if self.row_repeats:
            payload["row_repeats"] = {
                plan_id: plan.model_dump(mode="json")
                for plan_id, plan in self.row_repeats.items()
            }
        return payload

    @overload
    def iter_ops(self, op_type: None = None) -> Iterable[Op]: ...

    @overload
    def iter_ops(self, op_type: type[OpType]) -> Iterable[OpType]: ...

    def iter_ops(self, op_type: type[Op] | None = None) -> Iterable[Op]:
        return self.graph.iter_ops(op_type)

    def dependencies(self) -> dict[Op, set[Op]]:
        return self.graph.dependencies()


def _remap_plan_nodes(plan: RowRepeatPlan, mapping: dict[str, str]) -> RowRepeatPlan:
    """``plan`` with the graph node refs it names remapped by ``mapping``."""
    return plan.model_copy(
        update={
            "input_id": mapping.get(plan.input_id, plan.input_id),
            "gather_id": mapping.get(plan.gather_id, plan.gather_id),
            "invariants": tuple(
                binding.model_copy(
                    update={"node": mapping.get(binding.node, binding.node)}
                )
                for binding in plan.invariants
            ),
        }
    )


def _in_dependency_order(ops: dict[str, OpEntry]) -> list[OpEntry]:
    """Each op after the ops it reads; an unknown reference or a cycle is refused."""
    unknown = {ref for entry in ops.values() for ref in entry.inputs} - set(ops)
    if unknown:
        raise ValueError(f"graph ops reference unknown ids: {sorted(unknown)}")
    sorter = graphlib.TopologicalSorter(
        {op_id: entry.inputs for op_id, entry in ops.items()}
    )
    ordered: list[OpEntry] = []
    try:
        sorter.prepare()
        while sorter.is_active():
            for op_id in sorter.get_ready():
                ordered.append(ops[op_id])
                sorter.done(op_id)
    except graphlib.CycleError as exc:
        built = {entry.id for entry in ordered}
        remaining = {op_id for op_id in ops if op_id not in built}
        raise ValueError(f"cycle detected in graph ops: {sorted(remaining)}") from exc
    return ordered
