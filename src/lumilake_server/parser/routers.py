"""The typed router expansion: one list-mode LambdaOp per branch of a router."""

from collections.abc import Sequence

from lumilake_server.data_specs import PythonMode
from lumilake_server.ops.entries import LambdaOpEntry, OpEntry
from lumilake_server.ops.router_ops import ERROR_BRANCH, branch_lambda_code

from .constructs import DocumentOp, RouterOp

__all__ = ["expand_routers"]


def expand_routers(
    ops: Sequence[DocumentOp],
) -> tuple[list[OpEntry], frozenset[str]]:
    """Expand each typed router into per-branch lambdas; return the ops and the
    cleared branch ids."""
    expanded: list[OpEntry] = []
    cleared: set[str] = set()
    for entry in ops:
        if not isinstance(entry, RouterOp):
            if not isinstance(entry, OpEntry):
                raise TypeError("a document op reaches a router expansion lowered")
            expanded.append(entry)
            continue
        for branch in entry.branches:
            expanded.append(
                LambdaOpEntry(
                    id=f"{entry.id}.{branch}",
                    op="LambdaOp",
                    inputs=entry.inputs,
                    mode=PythonMode.LIST,
                    fn_name=f"route_{branch}",
                    code=branch_lambda_code(entry, branch),
                )
            )
            if branch != ERROR_BRANCH:
                cleared.add(f"{entry.id}.{branch}")
    return expanded, frozenset(cleared)
