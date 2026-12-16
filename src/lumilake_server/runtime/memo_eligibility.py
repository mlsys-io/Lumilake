"""Whether a runtime node may be memoized under a workflow's ``reuse: true``."""

from lumilake_server.data_specs import (
    PYTHON_TASK_TYPE,
    RETRIEVAL_TASK_TYPE,
    DataFrame,
    GraphTemplateData,
    ListData,
    NodeRead,
    PythonData,
)
from lumilake_server.parser import keyed_seed
from lumilake_server.runtime.memo import ReuseIneligible, is_commit_revision
from lumilake_server.runtime.runtime_ops import RuntimeOp

_SEED_FUNCTIONS = frozenset({keyed_seed.SEED_FN_NAME, keyed_seed.SAMPLE_FN_NAME})
_MODEL_TYPES = frozenset(
    {"inference", "embedding", "classification", "omni_text2image", "diffusion"}
)


def _seeded(node: RuntimeOp) -> bool:
    """Whether the runtime sends an effective non-null seed for each unit."""
    seed = node.inference_spec["seed"] if "seed" in node.inference_spec else None
    if isinstance(seed, int) and not isinstance(seed, bool):
        return True
    spec = node.data_spec
    if isinstance(spec, DataFrame) and spec.seeds is not None:
        if isinstance(spec.seeds, NodeRead):
            return True
        return bool(spec.seeds) and all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in spec.seeds
        )
    return False


def _pinned(node: RuntimeOp) -> bool:
    """Whether the dispatched model source carries a commit revision."""
    source = node.model_spec["source"] if "source" in node.model_spec else None
    return (
        isinstance(source, dict)
        and isinstance(source["revision"] if "revision" in source else None, str)
        and is_commit_revision(source["revision"])
    )


def memo_eligibility(node: RuntimeOp, workflow_reuse: bool) -> ReuseIneligible | None:
    """Why ``node`` is not memoized, or ``None`` when it may be."""
    if not workflow_reuse:
        return ReuseIneligible.DISABLED
    if node.task_type == "api":
        return ReuseIneligible.API
    if node.task_type == RETRIEVAL_TASK_TYPE:
        return ReuseIneligible.RETRIEVAL
    if node.task_type == PYTHON_TASK_TYPE:
        spec = node.data_spec
        if isinstance(spec, PythonData) and spec.fn_name in _SEED_FUNCTIONS:
            return ReuseIneligible.KEYED_SEED
        return None
    if node.task_type not in _MODEL_TYPES:
        return ReuseIneligible.UNSUPPORTED
    if node.task_type == "embedding":
        return ReuseIneligible.EMBEDDING
    if node.task_type != "inference":
        return ReuseIneligible.UNSUPPORTED
    if isinstance(node.data_spec, GraphTemplateData):
        return ReuseIneligible.AGGREGATE
    if (
        isinstance(node.data_spec, (DataFrame, ListData))
        and node.samples
        and not _seeded(node)
    ):
        return ReuseIneligible.UNSEEDED
    if not _pinned(node):
        return ReuseIneligible.UNPINNED
    return None
