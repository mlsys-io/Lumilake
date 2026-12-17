"""Built reuse graphs for the model-op tests."""

from functools import partial

from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder as B
from tests.support.workflows import compile_yaml as Y

IMG, REV = "sha256:" + "a" * 64, ", revision: " + "b" * 40
HEAD = (
    'reuse: true\ninputs: {Q: [a, b, a, a], S: ["0", "1", "0", "1"], Z: [x]}\nops:\n'
    "- {id: G, op: LambdaOp, inputs: [Z], fn_name: g, code: 'def g(c): return c[0]'}\n"
)
CHAT = (
    "- {id: A, op: LLMChatOp, inputs: [Q], config: {model: m, %s}%s,"
    " rowwise_template: '{q}', messages: [{role: user, content: p}],"
    " rowwise_columns: [{label: q, node: %s}]%s}\n"
)
SAMPLED = "temperature: 0.5, seed: 3, n: 2"
COMP = (
    "- {id: A, op: LLMCompletionOp, prompt: Q,"
    " config: {model: m, temperature: 0, seed: 3}%s}\n"
)
SEEDED = CHAT % ("temperature: 0.5", REV, "Q", ", rowwise_seed: {node: S}")
PLAIN = CHAT % (SAMPLED, REV, "Q", "")
CASES = [(PLAIN, 2, 4), (SEEDED, 3, 4), (COMP % REV, 4, 1)]


def trio(graph):
    base = next(i for i in graph.nodes if i.endswith("__memo")).removesuffix("__memo")
    return [graph.nodes[base + suffix] for suffix in ("__memo", "__infer", "")]


def build(op, image=IMG, head=HEAD):
    text = head + op + "outputs: [{name: out, ref: A}]\n"
    return B(worker_image_digest=image).build(Y(text))


def worker(graph, pipe):
    """The lookup and merge programs of ``graph``'s trio, run by ``pipe``."""
    lookup = trio(graph)[0]
    shape = lookup.data_spec.memo
    plan = [e.model_dump(mode="json", exclude_none=True) for e in lookup.data_spec.plan]
    return partial(
        pipe, plan, whole=shape.whole, seed=shape.seed, sampled=shape.sampled
    )
