"""Reading a router branch as a projection of its router's partition node."""

from dataclasses import dataclass, replace
from typing import Any

from pydantic import BaseModel

from lumilake_server import paths
from lumilake_server.data_specs import (
    Column,
    ColumnPlanEntry,
    ListData,
    NodeRead,
    NodeUpdate,
    PlanKind,
    remap_model,
)
from lumilake_server.runtime.runtime_graph.outputs import OpOutput
from lumilake_server.runtime.runtime_ops import RuntimeOp

BRANCHES_ROOT = paths.DotPath(paths.VALUE_FIELD, "branches").as_dotted()


@dataclass(frozen=True)
class BranchRead:
    """The partition node and branch name a projected router branch reads."""

    node: str
    branch: str


def branch_path(path: str | None, branch: str) -> str:
    """The runtime path of one branch list, from a list Lambda's read path."""
    head = f"{BRANCHES_ROOT}.{branch}"
    if not path or path == head:
        return head
    if path.startswith(f"{head}."):
        return path
    for root in (
        paths.VALUE_WHOLE_OUTPUT.as_dotted(),
        paths.WHOLE_OUTPUT.as_dotted(),
    ):
        if path == root:
            return head
        if path.startswith(f"{root}.") or path.startswith(f"{root}["):
            return head + path[len(root) :]
    return head


def project_branch_condition(
    condition: dict[str, str] | None, projections: dict[str, BranchRead]
) -> dict[str, str] | None:
    """Rewrite a node's condition to read a projected branch where it names one."""
    if condition is None or condition["node"] not in projections:
        return condition
    read = projections[condition["node"]]
    rewritten = dict(condition, node=read.node)
    if "path" in condition:
        rewritten["path"] = branch_path(condition["path"], read.branch)
    return rewritten


def project_branch_dependencies(
    dependencies: tuple[str, ...], projections: dict[str, BranchRead]
) -> tuple[str, ...]:
    """Rewrite dependencies on projected branches to their one partition node."""
    return tuple(
        dict.fromkeys(
            projections[dep].node if dep in projections else dep for dep in dependencies
        )
    )


def _node_update(
    projections: dict[str, BranchRead],
) -> NodeUpdate:
    def update(model: BaseModel, node: str) -> dict[str, Any] | None:
        read = projections.get(node)
        if read is None:
            return None
        if isinstance(model, ColumnPlanEntry):
            return {
                "kind": PlanKind.STAGE,
                "node": read.node,
                "branch": read.branch,
            }
        if isinstance(model, (NodeRead, Column, ListData)):
            return {
                "node": read.node,
                "path": branch_path(model.path, read.branch),
            }
        return None

    return update


def project_runtime_node(
    node: RuntimeOp, projections: dict[str, BranchRead]
) -> RuntimeOp:
    """Rewrite one runtime node's reads of projected router branches."""
    return node.model_copy(
        update={
            "data_spec": remap_model(
                node.data_spec, {}, node_update=_node_update(projections)
            ),
            "dependencies": project_branch_dependencies(node.dependencies, projections),
            "condition": project_branch_condition(node.condition, projections),
        }
    )


def branch_projection(
    output: OpOutput, projections: dict[str, BranchRead], op_id: str
) -> OpOutput:
    """Read one branch via its router's partition node output."""
    if op_id not in projections:
        return output
    read = projections[op_id]
    return replace(
        output,
        node=read.node,
        branch=read.branch,
        path=f"{BRANCHES_ROOT}.{read.branch}",
    )
