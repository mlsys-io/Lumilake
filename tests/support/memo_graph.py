"""Built reuse graphs for the model-op tests."""

from collections.abc import Callable
from functools import partial
from typing import Any

from lumilake_server.data_specs import PythonData
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from lumilake_server.runtime.runtime_ops import RuntimeOp
from tests.support.workflows import compile_yaml

WORKER_IMAGE_DIGEST = "sha256:" + "a" * 64
PINNED_REVISION = ", revision: " + "b" * 40
WORKFLOW_HEAD = (
    'reuse: true\ninputs: {Q: [a, b, a, a], S: ["0", "1", "0", "1"], Z: [x]}\nops:\n'
    "- {id: G, op: LambdaOp, inputs: [Z], fn_name: g, code: 'def g(c): return c[0]'}\n"
)
CHAT = (
    "- {id: A, op: LLMChatOp, inputs: [Q], config: {model: m, %s}%s,"
    " rowwise_template: '{q}', messages: [{role: user, content: p}],"
    " rowwise_columns: [{label: q, node: %s}]%s}\n"
)
SAMPLED = "temperature: 0.5, seed: 3, n: 2"
COMPLETION = (
    "- {id: A, op: LLMCompletionOp, prompt: Q,"
    " config: {model: m, temperature: 0, seed: 3}%s}\n"
)
SEEDED = CHAT % ("temperature: 0.5", PINNED_REVISION, "Q", ", rowwise_seed: {node: S}")
PLAIN = CHAT % (SAMPLED, PINNED_REVISION, "Q", "")
CASES: list[tuple[str, int, int]] = [
    (PLAIN, 2, 4),
    (SEEDED, 3, 4),
    (COMPLETION % PINNED_REVISION, 4, 1),
]


def trio(graph: RuntimeGraph) -> list[RuntimeOp]:
    lookup_id = next(node_id for node_id in graph.nodes if node_id.endswith("__memo"))
    base = lookup_id.removesuffix("__memo")
    return [graph.nodes[base + suffix] for suffix in ("__memo", "__infer", "")]


def build(
    op: str, image: str | None = WORKER_IMAGE_DIGEST, head: str = WORKFLOW_HEAD
) -> RuntimeGraph:
    text = head + op + "outputs: [{name: out, ref: A}]\n"
    builder = RuntimeGraphBuilder(worker_image_digest=image)
    return builder.build(compile_yaml(text))


def worker(graph: RuntimeGraph, pipe: Any) -> Callable[..., Any]:
    """The lookup and merge programs of ``graph``'s trio, run by ``pipe``."""
    lookup = trio(graph)[0]
    spec = lookup.data_spec
    assert isinstance(spec, PythonData)
    shape = spec.memo
    assert shape is not None
    plan = [entry.model_dump(mode="json", exclude_none=True) for entry in spec.plan]
    return partial(
        pipe, plan, whole=shape.whole, seed=shape.seed, sampled=shape.sampled
    )
