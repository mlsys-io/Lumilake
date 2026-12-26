"""Coverage for data-profile placeholder resolution in ``RuntimeGraphBuilder``."""

from typing import Any
from unittest.mock import patch

import pytest

from lumilake import envs
from lumilake.envs import _positive_float
from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import RetrievalParam
from lumilake_server.graphs import Graph
from lumilake_server.ops import (
    FormatOp,
    FormatSpec,
    LambdaOp,
    OpMessage,
    as_output,
    input_placeholder,
    lambda_op,
    llm_chat,
)
from lumilake_server.runtime import runtime_graph as rg
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.protocol import WorkflowSliceMeta
from lumilake_server.runtime.runtime_graph import _default_sql_sampler
from lumilake_server.utils import data_profile_offload
from lumilake_server.utils.data_profile_offload import (
    _build_sample_data_profile_queries,
    _collect_data_profile_param_candidates,
)
from tests.support.lumid_envs import set_lumid_env
from tests.support.retrieval import retrieval_op
from tests.support.worker_profiles import worker_profile


def _build_profile_node(compiled: Any, op_id: str) -> Any:
    builder = rg.RuntimeGraphBuilder()
    runtime = builder.build(compiled, task_type_override="data_profile")
    return runtime.nodes[op_id]


class TestStructuralOutputTypeDefault:
    def test_string_field_without_constraints_synthesizes_empty_string(self) -> None:
        stock = input_placeholder("Stock")
        planner = llm_chat(
            [OpMessage(role="user", content=stock)],
            config=GenerationConfig(model="x"),
            structural_outputs=[{"name": "code", "type": "string"}],
        )
        retrieval = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": (
                    "SELECT * FROM t WHERE symbol='{symbol}' " "AND code='{code}'"
                ),
                "params": [
                    {"label": "symbol", "node": stock.id},
                    {
                        "label": "code",
                        "node": planner.id,
                        "path": "items.output.code",
                    },
                ],
            },
            inputs=[stock, planner],
        )
        report = llm_chat(
            [OpMessage(role="user", content=retrieval)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", report)]).compile(Stock=["NVDA"])
        node = _build_profile_node(compiled, retrieval.id)
        queries = _build_sample_data_profile_queries(
            template=node.data_spec.template,
            params=node.data_spec.params,
            constraints=node.data_spec.constraints,
            num_samples=1,
            node_id=retrieval.id,
        )
        assert queries == ["SELECT * FROM t WHERE symbol='NVDA' AND code=''"]

    def test_int_field_defaults_to_zero(self) -> None:
        stock = input_placeholder("Stock")
        planner = llm_chat(
            [OpMessage(role="user", content=stock)],
            config=GenerationConfig(model="x"),
            structural_outputs=[{"name": "n", "type": "int"}],
        )
        retrieval = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM t WHERE n={n}",
                "params": [
                    {
                        "label": "n",
                        "node": planner.id,
                        "path": "items.output.n",
                    }
                ],
            },
            inputs=[stock, planner],
        )
        report = llm_chat(
            [OpMessage(role="user", content=retrieval)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", report)]).compile(Stock=["NVDA"])
        node = _build_profile_node(compiled, retrieval.id)
        queries = _build_sample_data_profile_queries(
            template=node.data_spec.template,
            params=node.data_spec.params,
            constraints=node.data_spec.constraints,
            num_samples=1,
            node_id=retrieval.id,
        )
        assert queries == ["SELECT * FROM t WHERE n=0"]

    def test_candidates_take_precedence(self) -> None:
        stock = input_placeholder("Stock")
        planner = llm_chat(
            [OpMessage(role="user", content=stock)],
            config=GenerationConfig(model="x"),
            structural_outputs=[
                {
                    "name": "side",
                    "type": "string",
                    "candidates": ["BUY", "SELL"],
                }
            ],
        )
        retrieval = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM t WHERE side='{side}'",
                "params": [
                    {
                        "label": "side",
                        "node": planner.id,
                        "path": "items.output.side",
                    }
                ],
            },
            inputs=[stock, planner],
        )
        report = llm_chat(
            [OpMessage(role="user", content=retrieval)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", report)]).compile(Stock=["NVDA"])
        node = _build_profile_node(compiled, retrieval.id)
        sample = node.data_spec.model_dump(exclude_none=True)["params"][0]["data"][
            "items"
        ][0]
        assert sample == "BUY"


class TestSampleValueShortCircuit:
    def test_upstream_data_retrieval_sample_value_is_used_directly(self) -> None:
        stock = input_placeholder("Stock")
        upstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT key FROM lookup WHERE s='{s}'",
                "params": [{"label": "s", "node": stock.id}],
                "sample_value": "K-123",
            },
            inputs=[stock],
        )
        downstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM facts WHERE key='{key}'",
                "params": [
                    {
                        "label": "key",
                        "node": upstream.id,
                        "path": "items.table.key",
                    }
                ],
            },
            inputs=[upstream],
        )
        llm = llm_chat(
            [OpMessage(role="user", content=downstream)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        node = _build_profile_node(compiled, downstream.id)
        sample = node.data_spec.model_dump(exclude_none=True)["params"][0]["data"][
            "items"
        ][0]
        assert sample == "K-123"

    def test_sample_value_projects_by_path_when_record_shaped(self) -> None:
        stock = input_placeholder("Stock")
        upstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT key, label FROM lookup WHERE s='{s}'",
                "params": [{"label": "s", "node": stock.id}],
                "sample_value": {"key": "K-7", "label": "alpha"},
            },
            inputs=[stock],
        )
        downstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM facts WHERE key='{key}'",
                "params": [
                    {
                        "label": "key",
                        "node": upstream.id,
                        "path": "items.table.key",
                    }
                ],
            },
            inputs=[upstream],
        )
        llm = llm_chat(
            [OpMessage(role="user", content=downstream)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        node = _build_profile_node(compiled, downstream.id)
        sample = node.data_spec.model_dump(exclude_none=True)["params"][0]["data"][
            "items"
        ][0]
        assert sample == "K-7"


class TestLiveSqlSampler:
    def test_sql_sampler_invoked_with_limit_when_no_sample_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(envs, "LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING", True)
        set_lumid_env(monkeypatch)

        calls: list[str] = []

        def fake_sampler(query: str) -> list[Any]:
            calls.append(query)
            return [{"key": "fetched-key"}]

        monkeypatch.setattr(rg._RuntimeProfileSamplers, "sql", fake_sampler)

        stock = input_placeholder("Stock")
        upstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT key FROM lookup WHERE s='{s}'",
                "params": [{"label": "s", "node": stock.id}],
            },
            inputs=[stock],
        )
        downstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM facts WHERE key='{key}'",
                "params": [
                    {
                        "label": "key",
                        "node": upstream.id,
                        "path": "items.table.key",
                    }
                ],
            },
            inputs=[upstream],
        )
        llm = llm_chat(
            [OpMessage(role="user", content=downstream)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        node = _build_profile_node(compiled, downstream.id)
        sample = node.data_spec.model_dump(exclude_none=True)["params"][0]["data"][
            "items"
        ][0]
        assert sample == "fetched-key"
        assert len(calls) == 1
        assert "LIMIT" in calls[0].upper()
        assert "SELECT key FROM lookup WHERE s='NVDA'" in calls[0]

    def test_empty_sampler_result_raises_explicit_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(envs, "LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING", True)
        set_lumid_env(monkeypatch)
        monkeypatch.setattr(
            rg._RuntimeProfileSamplers,
            "sql",
            lambda *_a, **_kw: [],
        )

        stock = input_placeholder("Stock")
        upstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT key FROM lookup WHERE s='{s}'",
                "params": [{"label": "s", "node": stock.id}],
            },
            inputs=[stock],
        )
        downstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM facts WHERE key='{key}'",
                "params": [
                    {
                        "label": "key",
                        "node": upstream.id,
                        "path": "items.table.key",
                    }
                ],
            },
            inputs=[upstream],
        )
        llm = llm_chat(
            [OpMessage(role="user", content=downstream)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        with pytest.raises(ValueError, match="returned 0 rows"):
            _build_profile_node(compiled, downstream.id)


class TestDefaultDenyLiveSampling:
    def _make_upstream_downstream(self) -> tuple[Any, Any, Any]:
        """Return (stock, upstream, downstream) chain with no sample_value."""
        stock = input_placeholder("Stock")
        upstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT key FROM lookup WHERE s='{s}'",
                "params": [{"label": "s", "node": stock.id}],
            },
            inputs=[stock],
        )
        downstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM facts WHERE key='{key}'",
                "params": [
                    {
                        "label": "key",
                        "node": upstream.id,
                        "path": "items.table.key",
                    }
                ],
            },
            inputs=[upstream],
        )
        return stock, upstream, downstream

    def test_live_sampling_default_denies_without_sample_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(envs, "LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING", False)

        stock, upstream, downstream = self._make_upstream_downstream()
        llm = llm_chat(
            [OpMessage(role="user", content=downstream)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        with pytest.raises(ValueError) as excinfo:
            _build_profile_node(compiled, downstream.id)
        message = str(excinfo.value)
        assert "sample_value" in message
        assert "LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING" in message

    def test_live_sampling_proceeds_when_env_var_is_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(envs, "LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING", True)
        set_lumid_env(monkeypatch)

        sample_calls: list[str] = []

        def fake_sampler(query: str) -> list[Any]:
            sample_calls.append(query)
            return [{"key": "live-key"}]

        monkeypatch.setattr(rg._RuntimeProfileSamplers, "sql", fake_sampler)

        stock, upstream, downstream = self._make_upstream_downstream()
        llm = llm_chat(
            [OpMessage(role="user", content=downstream)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        node = _build_profile_node(compiled, downstream.id)
        sample = node.data_spec.model_dump(exclude_none=True)["params"][0]["data"][
            "items"
        ][0]
        assert sample == "live-key"
        assert len(sample_calls) == 1
        assert "LIMIT" in sample_calls[0].upper()

    def test_sample_value_short_circuit_works_regardless_of_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(envs, "LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING", False)

        stock = input_placeholder("Stock")
        upstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT key FROM lookup WHERE s='{s}'",
                "params": [{"label": "s", "node": stock.id}],
                "sample_value": "static-key",
            },
            inputs=[stock],
        )
        downstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM facts WHERE key='{key}'",
                "params": [
                    {
                        "label": "key",
                        "node": upstream.id,
                        "path": "items.table.key",
                    }
                ],
            },
            inputs=[upstream],
        )
        llm = llm_chat(
            [OpMessage(role="user", content=downstream)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        with patch("lumilake_server.utils.lumid_data_client.post_json") as mock_post:
            node = _build_profile_node(compiled, downstream.id)
            mock_post.assert_not_called()

        sample = node.data_spec.model_dump(exclude_none=True)["params"][0]["data"][
            "items"
        ][0]
        assert sample == "static-key"


class TestRecursiveResolverAndCycleGuard:
    def test_two_hop_recursion_resolves_via_chained_sample_values(self) -> None:
        stock = input_placeholder("Stock")
        hop1 = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT a FROM t1 WHERE s='{s}'",
                "params": [{"label": "s", "node": stock.id}],
                "sample_value": "hop1-a",
            },
            inputs=[stock],
        )
        hop2 = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT b FROM t2 WHERE a='{a}'",
                "params": [{"label": "a", "node": hop1.id, "path": "items.table.a"}],
                "sample_value": "hop2-b",
            },
            inputs=[hop1],
        )
        downstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM t3 WHERE b='{b}'",
                "params": [{"label": "b", "node": hop2.id, "path": "items.table.b"}],
            },
            inputs=[hop2],
        )
        llm = llm_chat(
            [OpMessage(role="user", content=downstream)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        node = _build_profile_node(compiled, downstream.id)
        sample = node.data_spec.model_dump(exclude_none=True)["params"][0]["data"][
            "items"
        ][0]
        assert sample == "hop2-b"

    def test_cycle_in_upstream_chain_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When the live sampler is invoked recursively against a cyclic
        DAG, the visited-set guard must trip and raise."""
        # Build a fake graph_dict directly and call into the resolver,
        # because constructing a cyclic DAG through the public Op API
        # is intentionally blocked at graph compile time.
        stock = input_placeholder("Stock")
        op_a = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT x FROM ta WHERE k='{k}'",
                "params": [{"label": "k", "node": "OP_B", "path": "items.table.x"}],
            },
            inputs=[stock],
        )
        op_b = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT x FROM tb WHERE k='{k}'",
                "params": [{"label": "k", "node": op_a.id, "path": "items.table.x"}],
            },
            inputs=[stock],
        )
        graph_dict: dict[str, Any] = {
            stock.id: stock,
            op_a.id: op_a,
            "OP_B": op_b,
        }
        builder = rg.RuntimeGraphBuilder()
        with pytest.raises(ValueError, match="cycle"):
            builder._resolve_profile_param(
                owner_node_id=op_a.id,
                param=RetrievalParam(label="k", node="OP_B", path="items.table.x"),
                graph_dict=graph_dict,
                inputs_dict={stock.spec.name: ["NVDA"]},
                input_ops_by_id={},
                visited={op_a.id, "OP_B"},
            )


class TestUnsupportedUpstreamRejection:
    def test_format_op_upstream_is_rejected_with_actionable_message(
        self,
    ) -> None:
        stock = input_placeholder("Stock")
        fmt = FormatOp(FormatSpec(template="prefix-{s}"), s=stock)
        retrieval = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM t WHERE k='{k}'",
                "params": [{"label": "k", "node": fmt.id, "path": "items.output"}],
            },
            inputs=[fmt],
        )
        llm = llm_chat(
            [OpMessage(role="user", content=retrieval)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        with pytest.raises(ValueError) as excinfo:
            _build_profile_node(compiled, retrieval.id)
        message = str(excinfo.value)
        assert "FormatOp" in message
        assert "sample_value" in message
        assert "LUMILAKE_DISABLE_DATA_PROFILE" in message


class TestLambdaOpUpstreamSampleValue:
    def _build(self, lambda_op: LambdaOp, path: str | None = None) -> Any:
        retrieval = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM t WHERE k='{k}'",
                "params": [
                    (
                        {"label": "k", "node": lambda_op.id, "path": path}
                        if path
                        else {"label": "k", "node": lambda_op.id}
                    )
                ],
            },
            inputs=[lambda_op],
        )
        llm = llm_chat(
            [OpMessage(role="user", content=retrieval)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        return _build_profile_node(compiled, retrieval.id)

    def test_lambda_upstream_without_sample_value_is_rejected(self) -> None:
        stock = input_placeholder("Stock")
        terms = lambda_op([stock], lambda inputs: str(inputs[0]).upper())
        with pytest.raises(ValueError) as excinfo:
            self._build(terms)
        message = str(excinfo.value)
        assert "LambdaOp" in message
        assert "sample_value" in message
        assert "LUMILAKE_DISABLE_DATA_PROFILE" in message

    def test_lambda_upstream_sample_value_is_used_directly(self) -> None:
        stock = input_placeholder("Stock")
        terms = lambda_op([stock], lambda inputs: str(inputs[0]).upper())
        terms.sample_value = "K-123"
        node = self._build(terms)
        sample = node.data_spec.model_dump(exclude_none=True)["params"][0]["data"][
            "items"
        ][0]
        assert sample == "K-123"

    def test_lambda_upstream_sample_value_projects_by_path(self) -> None:
        stock = input_placeholder("Stock")
        terms = lambda_op([stock], lambda inputs: str(inputs[0]).upper())
        terms.sample_value = {"key": "K-7", "label": "alpha"}
        node = self._build(terms, path="items.output.key")
        sample = node.data_spec.model_dump(exclude_none=True)["params"][0]["data"][
            "items"
        ][0]
        assert sample == "K-7"


class TestApplyLimitToSampleSql:
    def test_for_update_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="sample_value"):
            rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
                "SELECT id FROM t FOR UPDATE", 5
            )

    def test_for_share_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="sample_value"):
            rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
                "SELECT id FROM t FOR SHARE", 5
            )

    def test_for_update_lowercase_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="sample_value"):
            rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
                "select id from t for update", 5
            )

    def test_normal_query_gets_outer_wrap(self) -> None:
        result = rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
            "SELECT id FROM t", 5
        )
        assert result.startswith("SELECT * FROM (")
        assert result.endswith(") AS _lumilake_sample LIMIT 5")

    def test_query_with_existing_limit_is_wrapped(self) -> None:
        result = rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
            "SELECT id FROM t LIMIT 10", 5
        )
        assert result.startswith("SELECT * FROM (")
        assert result.endswith(") AS _lumilake_sample LIMIT 5")

    def test_limit_inside_string_literal_does_not_bypass_wrap(self) -> None:
        result = rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
            "SELECT * FROM t WHERE note = 'LIMIT 100'", 5
        )
        assert result.startswith("SELECT * FROM (")
        assert result.endswith(") AS _lumilake_sample LIMIT 5")

    def test_limit_inside_comment_does_not_bypass_wrap(self) -> None:
        result = rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
            "SELECT * FROM t -- LIMIT 100", 5
        )
        assert result.startswith("SELECT * FROM (")
        assert result.endswith(") AS _lumilake_sample LIMIT 5")

    def test_large_inner_limit_is_capped_by_outer_wrap(self) -> None:
        result = rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
            "SELECT * FROM t LIMIT 1000000", 5
        )
        assert result.startswith("SELECT * FROM (")
        assert result.endswith(") AS _lumilake_sample LIMIT 5")

    def test_trailing_semicolon_is_stripped_before_wrap(self) -> None:
        result = rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
            "SELECT * FROM t;", 5
        )
        assert result.startswith("SELECT * FROM (")
        assert result.endswith(") AS _lumilake_sample LIMIT 5")
        assert ";)" not in result


class TestSampleQueryReadonlyValidation:
    def test_sample_query_with_cte_dml_is_rejected_statically(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
                "WITH x AS (DELETE FROM t RETURNING id) SELECT id FROM x", 5
            )
        msg = str(excinfo.value)
        assert "DELETE" in msg
        assert "sample_value" in msg

    def test_sample_query_with_top_level_dml_is_rejected_statically(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
                "DELETE FROM t WHERE id < 5", 5
            )
        msg = str(excinfo.value)
        assert "DELETE" in msg
        assert "sample_value" in msg

    def test_sample_query_with_multistatement_is_rejected_statically(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
                "SELECT 1; DELETE FROM t", 5
            )
        assert "sample_value" in str(excinfo.value)

    def test_sample_query_plain_select_passes_static_check(self) -> None:
        result = rg.RuntimeGraphBuilder._apply_limit_to_sample_sql(
            "SELECT id FROM t WHERE id = 1", 5
        )
        assert "LIMIT" in result.upper()
        assert "SELECT id FROM t WHERE id = 1" in result

    def test_sql_sampler_delegates_to_http_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_default_sql_sampler routes through lumid_retrieve_sample; the
        lumid-data-app server enforces read-only access server-side."""
        calls: list[str] = []

        def fake_retrieve(sql: str) -> list[Any]:
            calls.append(sql)
            return [{"id": 42}]

        monkeypatch.setattr(
            "lumilake_server.runtime.runtime_graph.retrieval.lumid_retrieve_sample",
            fake_retrieve,
        )
        result = _default_sql_sampler("SELECT id FROM t LIMIT 1")
        assert result == [{"id": 42}]
        assert calls == ["SELECT id FROM t LIMIT 1"]


class TestStructuralOutputsMissingOrFieldAbsent:
    def test_llm_without_structural_outputs_is_rejected_with_actionable_message(
        self,
    ) -> None:
        stock = input_placeholder("Stock")
        planner = llm_chat(
            [OpMessage(role="user", content=stock)],
            config=GenerationConfig(model="x"),
        )
        retrieval = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM t WHERE code='{code}'",
                "params": [
                    {
                        "label": "code",
                        "node": planner.id,
                        "path": "items.output.code",
                    }
                ],
            },
            inputs=[stock, planner],
        )
        report = llm_chat(
            [OpMessage(role="user", content=retrieval)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", report)]).compile(Stock=["NVDA"])
        with pytest.raises(ValueError) as excinfo:
            _build_profile_node(compiled, retrieval.id)
        message = str(excinfo.value)
        assert planner.id in message
        assert "items.output.code" in message
        assert "structural_outputs" in message

    def test_llm_with_structural_outputs_missing_referenced_field_is_rejected(
        self,
    ) -> None:
        stock = input_placeholder("Stock")
        planner = llm_chat(
            [OpMessage(role="user", content=stock)],
            config=GenerationConfig(model="x"),
            structural_outputs=[{"name": "foo", "type": "string"}],
        )
        retrieval = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM t WHERE code='{code}'",
                "params": [
                    {
                        "label": "code",
                        "node": planner.id,
                        "path": "items.output.code",
                    }
                ],
            },
            inputs=[stock, planner],
        )
        report = llm_chat(
            [OpMessage(role="user", content=retrieval)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", report)]).compile(Stock=["NVDA"])
        with pytest.raises(ValueError) as excinfo:
            _build_profile_node(compiled, retrieval.id)
        message = str(excinfo.value)
        assert "foo" in message
        assert "code" in message


class TestSqlSamplerTimeouts:
    def test_sql_sampler_routes_through_lumid_retrieve_sample(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_default_sql_sampler passes the query to lumid_retrieve_sample."""
        calls: list[str] = []

        def fake_retrieve(sql: str) -> list[Any]:
            calls.append(sql)
            return [{"id": 42}]

        monkeypatch.setattr(
            "lumilake_server.runtime.runtime_graph.retrieval.lumid_retrieve_sample",
            fake_retrieve,
        )
        result = _default_sql_sampler("SELECT id FROM t LIMIT 1")
        assert result == [{"id": 42}]
        assert len(calls) == 1
        assert calls[0] == "SELECT id FROM t LIMIT 1"

    def test_sql_sampler_translates_http_error_into_actionable_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(envs, "LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING", True)
        set_lumid_env(monkeypatch)

        def failing_sampler(query: str) -> list[Any]:
            raise RuntimeError("HTTP 504: Gateway Timeout")

        monkeypatch.setattr(rg._RuntimeProfileSamplers, "sql", failing_sampler)

        stock = input_placeholder("Stock")
        upstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT key FROM lookup WHERE s='{s}'",
                "params": [{"label": "s", "node": stock.id}],
            },
            inputs=[stock],
        )
        downstream = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM facts WHERE key='{key}'",
                "params": [
                    {
                        "label": "key",
                        "node": upstream.id,
                        "path": "items.table.key",
                    }
                ],
            },
            inputs=[upstream],
        )
        llm = llm_chat(
            [OpMessage(role="user", content=downstream)],
            config=GenerationConfig(model="x"),
        )
        compiled = Graph.from_ops([as_output("r", llm)]).compile(Stock=["NVDA"])
        with pytest.raises(ValueError) as excinfo:
            _build_profile_node(compiled, downstream.id)

        message = str(excinfo.value)
        assert upstream.id in message
        assert "sample_value" in message


class TestCollectorTypeDefaultFallback:
    def test_string_constraint_without_variants_yields_empty_string(self) -> None:
        result = _collect_data_profile_param_candidates(
            params=[],
            constraints=[{"name": "x", "type": "string"}],
        )
        assert result == {"x": [""]}

    def test_int_constraint_defaults_to_zero(self) -> None:
        result = _collect_data_profile_param_candidates(
            params=[],
            constraints=[{"name": "n", "type": "int"}],
        )
        assert result == {"n": [0]}

    def test_datetime_constraint_defaults_to_epoch_string(self) -> None:
        result = _collect_data_profile_param_candidates(
            params=[],
            constraints=[{"name": "d", "type": "datetime"}],
        )
        assert result == {"d": ["1970-01-01"]}


class TestTimeoutEnvValidation:
    def test_envs_rejects_zero_timeout(self) -> None:
        result = _positive_float("LUMILAKE_TEST_TIMEOUT_S", "0", 5.0)
        assert result == 5.0

    def test_envs_rejects_negative_timeout(self) -> None:
        result = _positive_float("LUMILAKE_TEST_TIMEOUT_S", "-3.5", 10.0)
        assert result == 10.0

    def test_envs_rejects_non_finite_values(self) -> None:
        for raw in ("nan", "inf", "-inf"):
            result = _positive_float("LUMILAKE_TEST_TIMEOUT_S", raw, 5.0)
            assert result == 5.0, f"{raw!r} should fall back to default"

    def test_default_sql_sampler_passes_query_to_http_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_default_sql_sampler delegates entirely to lumid_retrieve_sample."""
        received: list[str] = []

        def fake_retrieve(sql: str) -> list[Any]:
            received.append(sql)
            return [{"id": 1}]

        monkeypatch.setattr(
            "lumilake_server.runtime.runtime_graph.retrieval.lumid_retrieve_sample",
            fake_retrieve,
        )
        result = _default_sql_sampler("SELECT id FROM t LIMIT 1")
        assert result == [{"id": 1}]
        assert received == ["SELECT id FROM t LIMIT 1"]

    def test_default_sql_sampler_returns_empty_list_when_http_client_returns_empty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "lumilake_server.runtime.runtime_graph.retrieval.lumid_retrieve_sample",
            lambda sql: [],
        )
        result = _default_sql_sampler("SELECT id FROM t LIMIT 1")
        assert result == []


class TestStatementWrittenByTheJob:
    """A retrieval whose whole statement comes from a step of the job."""

    def _graphs(self, table: str | None, sample: str | None) -> dict[str, Any]:
        stock = input_placeholder("Stock")
        writer = lambda_op([stock], lambda inputs: "SELECT 1 FROM t")
        writer.sample_value = sample
        written = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "{sql}",
                "rows": "table",
                "params": [{"label": "sql", "node": writer.id, "path": "items.output"}],
                **({"table": table} if table else {}),
            },
            inputs=[writer],
        )
        known = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT * FROM prices WHERE s='{s}'",
                "rows": "table",
                "params": [{"label": "s", "node": stock.id}],
            },
            inputs=[stock],
        )
        graph = Graph.from_ops([as_output("w", written), as_output("k", known)])
        return {"g": graph.compile(Stock=["NVDA"])}

    def _tasks(self, graphs: dict[str, Any]) -> Any:
        meta = WorkflowSliceMeta(
            public_graph_name="g",
            template_hash="h",
            slice_index=0,
            slice_start=0,
            slice_length=1,
            total_length=1,
            varying_input_keys=(),
        )
        return data_profile_offload.build_request_data_profile_tasks(
            request_id="req-1", graphs=graphs, workflow_slices={"g": meta}
        )

    def _specs(self, tasks: Any) -> dict[str, Any]:
        return {
            node.data_spec.template: node.data_spec
            for task in tasks
            for node in task.nodes.values()
        }

    @pytest.mark.parametrize(
        ("table", "sample"),
        [(None, None), ("t", None), (None, "SELECT 1 FROM t")],
    )
    def test_left_unprofiled_and_logged_once_without_both_hints(
        self, table: str | None, sample: str | None
    ) -> None:
        with patch.object(data_profile_offload, "_logger") as log:
            specs = self._specs(self._tasks(self._graphs(table, sample)))
        assert list(specs) == ["SELECT * FROM prices WHERE s='{s}'"]
        assert log.info.call_count == 1

    def test_an_llm_statement_with_structural_outputs_is_profiled(self) -> None:
        stock = input_placeholder("Stock")
        writer = llm_chat(
            [OpMessage(role="user", content=stock)],
            config=GenerationConfig(model="x"),
            structural_outputs=[
                {"name": "sql", "type": "string", "candidates": ["SELECT 1 FROM t"]}
            ],
        )
        written = retrieval_op(
            data_spec={
                "type": "lumid",
                "mode": "sql",
                "template": "{sql}",
                "table": "t",
                "rows": "table",
                "params": [
                    {"label": "sql", "node": writer.id, "path": "items.output.sql"}
                ],
            },
            inputs=[writer],
        )
        compiled = Graph.from_ops([as_output("w", written)]).compile(Stock=["NVDA"])
        spec = self._specs(self._tasks({"g": compiled}))["{sql}"]
        queries = _build_sample_data_profile_queries(
            template=spec.template,
            params=spec.params,
            constraints=spec.constraints,
            num_samples=1,
            node_id="w",
        )
        assert queries == ["SELECT 1 FROM t"]

    def test_the_job_is_planned_without_that_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_lumid_env(monkeypatch)
        graph = rg.RuntimeGraphBuilder().build(self._graphs(None, None)["g"])
        worker = worker_profile(
            task_types={op.task_type for op in graph.nodes.values()}, cpu_cores=4
        )
        schedule = HaloOptimizer().generate_schedule(graph, ["w"], {"w": worker}, {})
        assert len(schedule.worker_assignment["w"]) == len(graph.nodes)

    def test_profiled_with_both_hints_and_a_wrong_table_still_fails(self) -> None:
        tasks = self._tasks(self._graphs("no_such_table", "SELECT 1 FROM t"))
        assert self._specs(tasks)["{sql}"].table == "no_such_table"
        with (
            patch.object(
                data_profile_offload,
                "lumid_profile",
                side_effect=RuntimeError("relation does not exist"),
            ),
            pytest.raises(RuntimeError, match="relation does not exist"),
        ):
            data_profile_offload.run_data_profile_task(tasks[0])
