"""Reading a router branch as a projection of its router's partition node."""

from dataclasses import replace
from typing import Any

from pydantic import BaseModel

from lumilake_server.data_specs import ColumnPlanEntry, PlanKind
from lumilake_server.runtime.runtime_graph.outputs import OpOutput
from lumilake_server.runtime.runtime_ops import RuntimeOp

BRANCHES_ROOT = "value.branches"


def branch_path(path: str | None, branch: str) -> str:
    """The runtime path of one branch list, from a list Lambda's read path."""
    head = f"{BRANCHES_ROOT}.{branch}"
    if not path or path == head:
        return head
    if path.startswith(f"{head}."):
        return path
    for root in ("value.items.output", "items.output"):
        if path == root:
            return head
        if path.startswith(f"{root}.") or path.startswith(f"{root}["):
            return head + path[len(root) :]
    return head


def project_branch_condition(
    condition: dict[str, str] | None, projections: dict[str, tuple[str, str]]
) -> dict[str, str] | None:
    """Rewrite a node's condition to read a projected branch where it names one."""
    if condition is None or condition.get("node") not in projections:
        return condition
    partition_id, branch = projections[condition["node"]]
    rewritten = dict(condition, node=partition_id)
    if condition.get("path") is not None:
        rewritten["path"] = branch_path(condition["path"], branch)
    return rewritten


def project_branch_dependencies(
    dependencies: tuple[str, ...], projections: dict[str, tuple[str, str]]
) -> tuple[str, ...]:
    """Rewrite dependencies on projected branches to their one partition node."""
    return tuple(
        dict.fromkeys(
            projections[dep][0] if dep in projections else dep for dep in dependencies
        )
    )


def _rewrite(value: Any, projections: dict[str, tuple[str, str]]) -> Any:
    if isinstance(value, BaseModel):
        return _rewrite_model(value, projections)
    if isinstance(value, dict):
        return {key: _rewrite(item, projections) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite(item, projections) for item in value]
    if isinstance(value, tuple):
        return tuple(_rewrite(item, projections) for item in value)
    return value


def _rewrite_model(
    model: BaseModel, projections: dict[str, tuple[str, str]]
) -> BaseModel:
    node = model.__dict__.get("node")
    if isinstance(node, str) and node in projections:
        partition_id, branch = projections[node]
        update: dict[str, Any] = {"node": partition_id}
        if isinstance(model, ColumnPlanEntry):
            update = {"kind": PlanKind.STAGE, "node": partition_id, "branch": branch}
        elif "path" in type(model).model_fields:
            update["path"] = branch_path(model.__dict__.get("path"), branch)
        return model.model_copy(update=update)
    fields = type(model).model_fields
    updates: dict[str, Any] = {}
    for name, value in model.__dict__.items():
        if (
            name in fields
            and not fields[name].is_required()
            and name not in model.model_fields_set
            and value is None
        ):
            continue
        rewritten = _rewrite(value, projections)
        if rewritten is not value:
            updates[name] = rewritten
    if not updates:
        return model
    return model.model_copy(update=updates)


def project_runtime_node(
    node: RuntimeOp, projections: dict[str, tuple[str, str]]
) -> RuntimeOp:
    """Rewrite one runtime node's reads of projected router branches."""
    return node.model_copy(
        update={
            "data_spec": _rewrite(node.data_spec, projections),
            "dependencies": project_branch_dependencies(node.dependencies, projections),
            "condition": project_branch_condition(node.condition, projections),
        }
    )


def branch_projection(
    output: OpOutput, projections: dict[str, tuple[str, str]], op_id: str
) -> OpOutput:
    """Read one branch via its router's partition node output."""
    if op_id not in projections:
        return output
    partition_id, branch = projections[op_id]
    return replace(
        output, node=partition_id, branch=branch, path=f"{BRANCHES_ROOT}.{branch}"
    )
