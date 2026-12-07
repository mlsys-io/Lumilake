from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lumilake_server.runtime.runtime_ops import RuntimeOp


@dataclass(frozen=True, slots=True)
class DBQuery:
    """Represents a templated SQL query defined in the YAML graph."""

    name: str
    sql: str
    parameters: dict[str, Any]
    post_llm: bool = False
    result_mappings: dict[str, str] = field(default_factory=dict)
    required_inputs: Sequence[str] = field(default_factory=tuple)
    param_types: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class QueryPlanChoice:
    """Plan outcome (cost/explain)."""

    plan_id: str
    description: str
    cost: float | None
    raw_cost: float | None = None
    explain_json: Any | None = None
    footprints: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScheduleNode:
    """The facts the DP solver derives about one runtime op and the op itself."""

    op: RuntimeOp
    engine: str
    db_queries: tuple[DBQuery, ...] = ()
    parent: str | None = None

    @property
    def node_id(self) -> str:
        return self.op.node_id


@dataclass(frozen=True, slots=True)
class Worker:
    """An execution worker (GPU or CPU) with its task types and owned GPU fraction."""

    id: str
    kind: str  # "gpu" or "cpu"
    device: str
    capacity: float = 1.0
    task_types: frozenset[str] = frozenset()
    gpu_memory_fraction: float | None = None
