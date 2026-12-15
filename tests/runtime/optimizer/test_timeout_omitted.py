import pytest

from lumilake_server.data_specs import PythonData
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.data_specs import runtime_op


@pytest.mark.parametrize(
    "flags, expected",
    [((True, True), True), ((True, False), False), ((False,), False)],
)
def test_timeout_omitted_survives_dedupe_only_when_all_omitted(flags, expected):
    graphs = {}
    for i, omitted in enumerate(flags):
        spec = {
            "code": "def f(r):\n    return r\n",
            "fn_name": "f",
            "timeout_s": 600,
            "timeout_omitted": omitted,
        }
        op = runtime_op(str(i), "python", "python", "", spec, {}, {}, dependencies=())
        graphs[str(i)] = RuntimeGraph(
            nodes={str(i): op},
            node_order=[str(i)],
            output_node_map={},
            dsl_to_runtime={"S": [str(i)]},
        )
    merged, _, _ = HaloOptimizer().optimize_graphs(graphs)
    (node,) = merged.nodes.values()
    assert isinstance(node.data_spec, PythonData)
    assert node.data_spec.timeout_omitted is expected
