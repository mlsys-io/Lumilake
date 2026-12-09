"""A key-form seed draws one seed per row key, and the runtime passes it per row."""

import pytest

from lumilake_server.data_specs import KeySeed, NodeRead, PythonData, PythonMode
from lumilake_server.graphs import Graph
from lumilake_server.ops.entries import LambdaOpEntry, OpType
from lumilake_server.ops.util_ops import check_seed_mode
from lumilake_server.parser.common import ParsedGraph
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from lumilake_server.utils import lambda_runtime
from tests.support.seeds import documented_seed

_ROWS = [{"case_id": c} for c in ("c1", "c2", "c1")]
_KEY = {"node": "Cases", "path": "items.output.case_id"}


def test_the_prf_is_stable_in_its_four_inputs() -> None:
    """The same job seed, op id, round and key draw the same seed twice."""
    first = lambda_runtime.keyed_seed(7, "Answer", None, "c1")
    assert first == lambda_runtime.keyed_seed(7, "Answer", None, "c1")
    assert (
        first == documented_seed(["c1"], seed=7, op_id="Answer", round_number=None)[0]
    )
    # Any of the four inputs changing draws a different seed.
    assert first != lambda_runtime.keyed_seed(7, "Answer", None, "c2")
    assert first != lambda_runtime.keyed_seed(8, "Answer", None, "c1")
    assert first != lambda_runtime.keyed_seed(7, "Other", None, "c1")
    assert first != lambda_runtime.keyed_seed(7, "Answer", 2, "c1")
    assert 0 <= first < lambda_runtime.SEED_MODULUS


def test_a_shared_pairing_draws_one_seed_for_a_repeated_key() -> None:
    """Rows that carry the same key draw the same seed, in any order."""
    keys = [row["case_id"] for row in _ROWS]
    drawn = [lambda_runtime.keyed_seed(7, "Answer", None, key) for key in keys]
    assert drawn == documented_seed(keys, seed=7, op_id="Answer", round_number=None)
    assert drawn[0] == drawn[2]


def test_a_seed_is_refused_on_a_mode_that_does_not_run_per_row() -> None:
    """Only row and expand call the function once per row, so only they seed."""
    check_seed_mode(PythonMode.ROW)
    check_seed_mode(PythonMode.EXPAND)
    for mode in (PythonMode.LIST, PythonMode.ALIGNED, PythonMode.REDUCE):
        with pytest.raises(ValueError, match="seed is available in modes"):
            check_seed_mode(mode)


def test_a_seeded_lambda_step_reads_its_key_column() -> None:
    """A seeded row Lambda tags the plan entry its key column reads."""
    cases = LambdaOpEntry(
        id="Cases",
        op=OpType.LAMBDA,
        inputs=[],
        fn_name="cases",
        code="def cases(row):\n    return row[0]\n",
    )
    draw = LambdaOpEntry(
        id="Draw",
        op=OpType.LAMBDA,
        inputs=["Cases"],
        fn_name="draw",
        code="def draw(row, seed):\n    return '%d' % seed\n",
        seed=NodeRead(node="Cases", path="items.output.case_id"),
    )
    graph = RuntimeGraphBuilder().build(
        Graph.from_entries(
            ParsedGraph(ops={"Cases": cases, "Draw": draw}, inputs={})
        ).compile()
    )
    node = graph.nodes[draw.id]
    data_spec = node.data_spec
    assert isinstance(data_spec, PythonData)
    roles = [entry.role for entry in data_spec.plan]
    assert "seed" in roles
    assert "Cases" in node.dependencies


def test_a_seeded_plan_carries_the_key_form_before_lowering() -> None:
    """A spec keeps a key form until the parser lowers it to a column read."""
    draw = LambdaOpEntry(
        id="Draw",
        op=OpType.LAMBDA,
        inputs=["Cases"],
        fn_name="draw",
        code="def draw(row, seed):\n    return '%d' % seed\n",
        seed=KeySeed.model_validate({"key": _KEY, "pairing": "shared"}),
    )
    assert isinstance(draw.seed, KeySeed)
    assert draw.seed.pairing.value == "shared"
