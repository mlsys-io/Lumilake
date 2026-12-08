"""n8n code nodes and the ChatTrigger input node."""

import re

from lumilake_server.data_specs import PythonMode
from lumilake_server.ops.entries import InputOpEntry, LambdaOpEntry, OpEntry
from lumilake_server.ops.util_ops import build_lambda_spec

from ..common import make_id as _make_id
from ..n8n_models import N8nChatTriggerNode, N8nCodeNode
from . import references, shared
from .entries import OpContext


def make_code(
    node: N8nCodeNode, ctx: OpContext, node_name: str
) -> tuple[list[OpEntry], str]:
    params = node.parameters
    code = params.python_code
    notes = node.notes

    input_names = notes.input
    if input_names is None or input_names == []:
        input_names = references.main_incoming(node_name, ctx.incoming, ctx.node_map)
    if not input_names:
        raise ValueError(f"Code node '{node_name}' missing inputs")

    if not isinstance(code, str) or not code.strip():
        raise ValueError(f"Code node '{node_name}' missing pythonCode")

    input_ids: list[str] = []
    for name in input_names:
        if name not in ctx.op_ids:
            raise ValueError(f"Code node '{node_name}' unknown input '{name}'")
        input_ids.append(ctx.op_ids[name])

    fn_name = _safe_fn_name(node_name)
    fn_code = _wrap_code(fn_name, code)
    spec = build_lambda_spec(
        {
            "fn_name": fn_name,
            "code": fn_code,
            "mode": notes.mode if notes.mode is not None else PythonMode.ROW,
            "by": notes.by,
            "image": notes.image,
            "timeout_s": notes.timeout_s,
            "memory_mb": notes.memory_mb,
            "expected_runtime_s": notes.expected_runtime_s,
            "cache": notes.cache,
        },
        f"Code node '{node_name}'",
        names={"timeout_s": "timeout-s", "expected_runtime_s": "expected-runtime-s"},
    )
    sample_value = notes.sample_value
    if sample_value is None:
        if notes.has_sample_value:
            raise ValueError(
                f"Code node '{node_name}' notes 'sample-value' must be a "
                "non-null JSON value"
            )
    entry = LambdaOpEntry(
        id=_make_id(ctx.scope, "lambda", node_name),
        op="LambdaOp",
        inputs=input_ids,
        sample_value=sample_value,
        **spec.model_dump(by_alias=True, exclude_none=True),
    )
    return [entry], entry.id


def make_trigger(
    node: N8nChatTriggerNode, ctx: OpContext, node_name: str
) -> tuple[list[OpEntry], str]:
    matched_key = shared.resolve_input_key(node_name, ctx.inputs)
    entry = InputOpEntry(
        id=_make_id(ctx.scope, "input", node_name),
        op="InputOp",
        inputs=[],
        name=matched_key,
    )
    return [entry], entry.id


def code_dependencies(node: N8nCodeNode, ctx: OpContext) -> list[str]:
    deps = node.notes.input
    if deps is None or deps == []:
        deps = references.main_incoming(node.name, ctx.incoming, ctx.node_map)
    return [dep for dep in deps if dep]


def trigger_dependencies(node: N8nChatTriggerNode, ctx: OpContext) -> list[str]:
    return []


def _safe_fn_name(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "lambda_fn"
    if slug[0].isdigit():
        slug = f"fn_{slug}"
    return slug


def _wrap_code(fn_name: str, code: str) -> str:
    stripped = code.strip()
    if stripped.startswith(("def ", "lambda ")):
        return stripped
    lines = stripped.splitlines() or [""]
    indented = "\n".join("    " + line for line in lines)
    return f"def {fn_name}(args):\n{indented}"
