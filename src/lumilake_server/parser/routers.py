"""The typed router expansion: one list-mode LambdaOp per branch of a router."""

from collections.abc import Sequence

from lumilake_server.data_specs import PythonMode
from lumilake_server.ops.router_ops import ERROR_BRANCH, branch_lambda_code

from .constructs import DocumentOp, LambdaDoc, RouterOp

__all__ = ["expand_routers"]


def expand_routers(ops: Sequence[DocumentOp]) -> list[DocumentOp]:
    """Expand each typed router into its per-branch lambda documents."""
    expanded: list[DocumentOp] = []
    for entry in ops:
        if not isinstance(entry, RouterOp):
            expanded.append(entry)
            continue
        for branch in entry.branches:
            expanded.append(
                LambdaDoc(
                    id=f"{entry.id}.{branch}",
                    op="LambdaOp",
                    inputs=entry.inputs,
                    mode=PythonMode.LIST,
                    fn_name=f"route_{branch}",
                    code=branch_lambda_code(entry, branch),
                    clears_markers=branch != ERROR_BRANCH,
                )
            )
    return expanded
