"""Built reuse graphs for the model-op tests."""

from functools import partial

from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from tests.support.workflows import compile_yaml

WORKER_IMAGE_DIGEST = "sha256:" + "a" * 64
PINNED_REVISION = ", model_revision: " + "b" * 40
WORKFLOW_HEAD = (
    'reuse: true\ninputs: {Q: [a, b, a, a], S: ["0", "1", "0", "1"], Z: [x]}\nops:\n'
    "- {id: G, op: LambdaOp, inputs: [Z], fn_name: g, code: 'def g(c): return c[0]'}\n"
)
ROW_HEAD = WORKFLOW_HEAD + (
    "- {id: P, op: LambdaOp, inputs: [Q], mode: row, fn_name: p,"
    " code: 'def p(q): return q + \"!\"'}\n"
)
REDUCE_HEAD = WORKFLOW_HEAD + (
    "- {id: R, op: LambdaOp, inputs: [Q], mode: reduce, by: value, fn_name: r,"
    " code: 'def r(c): return [len(c)]'}\n"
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
CASES = [(PLAIN, 2, 4), (SEEDED, 3, 4), (COMPLETION % PINNED_REVISION, 4, 1)]


def trio(graph):
    lookup_id = next(node_id for node_id in graph.nodes if node_id.endswith("__memo"))
    base = lookup_id.removesuffix("__memo")
    return [graph.nodes[base + suffix] for suffix in ("__memo", "__infer", "")]


def build(op, image=WORKER_IMAGE_DIGEST, head=WORKFLOW_HEAD):
    text = head + op + "outputs: [{name: out, ref: A}]\n"
    builder = RuntimeGraphBuilder(flowmesh_worker_image_digest=image)
    return builder.build(compile_yaml(text))


def worker(graph, pipe):
    """The lookup and merge programs of ``graph``'s trio, run by ``pipe``."""
    lookup = trio(graph)[0]
    shape = lookup.data_spec.memo
    plan = [
        entry.model_dump(mode="json", exclude_none=True)
        for entry in lookup.data_spec.plan
    ]
    return partial(
        pipe, plan, whole=shape.whole, seed=shape.seed, sampled=shape.sampled
    )
