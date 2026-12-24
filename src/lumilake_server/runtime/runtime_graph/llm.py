import re
from collections.abc import Sequence
from typing import Any, cast

from lumilake import envs
from lumilake_server import paths
from lumilake_server.common import ApiConfig
from lumilake_server.data_specs import (
    PYTHON_TASK_TYPE,
    SEED_ROLE,
    Column,
    ColumnPlanEntry,
    DataFrame,
    DataSpecModel,
    DataType,
    FormatArgument,
    FormatConfig,
    FormatStep,
    GraphTemplate,
    GraphTemplateData,
    JoinHow,
    ListData,
    LiteralColumn,
    MemoHelper,
    MemoModel,
    Message,
    NodeColumn,
    NodeRead,
    PlanKind,
    PythonData,
    PythonMode,
    SeedRole,
    TemplateOptions,
)
from lumilake_server.ops import (
    DataOp,
    FormatOp,
    InputOp,
    JoinOp,
    LambdaOp,
    LLMOp,
    MessageOp,
    Op,
    ParseOp,
)
from lumilake_server.ops.embedding_ops import EmbeddingOp
from lumilake_server.ops.llm_ops import (
    ImageGenerationOp,
    LLMChatOp,
    LLMCompletionOp,
    RowwiseChatOp,
)
from lumilake_server.ops.util_ops import RowLambdaFn, SubmittedFunction
from lumilake_server.runtime import lambda_task_helpers, python_step
from lumilake_server.runtime.flowmesh_client import (
    is_api_origin_trusted,
    resolve_api_credential,
)
from lumilake_server.runtime.memo_types import MemoFingerprint, ReuseIneligible
from lumilake_server.runtime.runtime_graph.base import (
    _default_output_destination,
)
from lumilake_server.runtime.runtime_graph.embedding import _EmbeddingBuilder
from lumilake_server.runtime.runtime_graph.graph import (
    _API_CREDENTIAL_PLACEHOLDER,
    Roles,
)
from lumilake_server.runtime.runtime_graph.lowering import (
    LoweringContext,
    LoweringResult,
    Phase,
    has_lowering,
    register,
)
from lumilake_server.runtime.runtime_graph.outputs import (
    OutputKind,
    column_row_count,
    emits_one_item_per_row,
    is_api_task,
    item_relative_path,
    output_row_count,
)
from lumilake_server.runtime.runtime_ops import RuntimeOp
from lumilake_server.utils import lambda_runtime


def _emits_one_seed_per_row(op: Op) -> bool:
    """Whether the op is a supported seed producer, whose output holds one
    integer per row so a seed read from it pairs with the rowwise prompts.
    Only a ``LambdaOp`` and a local non-rowwise ``LLMChatOp`` that carries
    ``structural_outputs`` qualify: a retrieval, an API task, and a grouped
    op hold a list per group instead, a completion op and a chat op without
    structural outputs emit text, and any other op lowers to no runtime node
    that could supply a seed."""
    if isinstance(op, LambdaOp):
        return True
    return (
        isinstance(op, LLMChatOp)
        and op.spec.structural_outputs is not None
        and emits_one_item_per_row(op)
    )


def _literal_seed(value: Any, llm_op_id: str) -> int | None:
    """Convert one literal seed value, mapping an empty or null entry to
    ``None`` so the op's own seed applies to that row."""
    if value is None or value == "" or value == "null":
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"LLMChatOp {llm_op_id} rowwise_seed value {value!r} is not an"
            " integer or null"
        ) from exc


def _memo_entry(
    label: str,
    node: str | None,
    path: str | None,
    values: list[Any] | str | None = None,
    role: SeedRole | None = None,
) -> ColumnPlanEntry:
    """One lookup plan entry, read raw: literal values or an upstream stage."""
    if isinstance(values, str):
        raise ValueError(f"reuse cannot read the unresolved column {label!r}")
    if node is None:
        return ColumnPlanEntry(
            kind=PlanKind.LITERAL, label=label, values=values, role=role
        )
    relative = item_relative_path(path) if path else None
    return ColumnPlanEntry(
        kind=PlanKind.STAGE,
        label=label,
        node=node,
        path=relative,
        values=values,
        role=role,
    )


class _LLMBuilder(_EmbeddingBuilder):
    @staticmethod
    def _pairing_row_count(
        column: LiteralColumn | NodeColumn,
        upstream: Op | None,
        inputs_dict: dict[str, list[str]],
        graph_dict: dict[str, Op],
    ) -> int | None:
        """The rows a column pairs by position, or ``None`` when its upstream is
        an inner or full join, which sets its own row count from its keys."""
        if isinstance(upstream, JoinOp) and upstream.spec.how is not JoinHow.LEFT:
            return None
        return column_row_count(column, inputs_dict, graph_dict)

    def _row_condition(
        self,
        condition: dict[str, str] | None,
        consumer_row_count: int,
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        dsl_to_runtime: dict[str, list[str]] | None,
    ) -> dict[str, str] | None:
        """Validate a condition gates a whole task: fail closed when both the
        condition source and the consumer produce multiple rows, since a single
        gate cannot select which row's value to test."""
        if condition is None:
            return None
        node = condition.get("node")
        if node is None:
            return condition
        source = graph_dict.get(node)
        if source is None:
            return condition
        source_row_count = output_row_count(source, inputs_dict, graph_dict)
        if (
            source_row_count is not None
            and source_row_count > 1
            and consumer_row_count > 1
        ):
            raise ValueError(
                f"Condition node '{node}' produces {source_row_count} rows and"
                f" the consumer produces {consumer_row_count} rows; a condition"
                " can only gate a whole task, so this shape is not supported."
            )
        return condition

    def _api_prior_prompt(
        self,
        op: RowwiseChatOp,
        inputs_dict: dict[str, list[str]],
    ) -> list[str] | None:
        """Resolve an API-backed op's user message to a literal prior prompt
        (an API result carries no ``metadata.prompt``, so inline the message
        that was sent; only literal content can be inlined). Returns ``None``
        when the prompt is runtime-derived; the caller fails closed in that
        case, because API mode cannot reconstruct the history at dispatch
        time."""
        messages = op.messages.resolved() if isinstance(op.messages, MessageOp) else []
        if len(messages) != 1 or messages[0].role != "user":
            raise ValueError(
                f"LLMChatOp '{op.id}' return_history prior prompt must be a"
                " single user message; API mode cannot replay system messages"
                " or earlier turns with their roles, so this shape is not"
                " supported."
            )
        content = messages[0].content
        if isinstance(content, str):
            return [content]
        if isinstance(content, InputOp):
            values = inputs_dict.get(content.spec.name)
            if not values:
                raise ValueError(
                    f"LLMChatOp '{op.id}' return_history references InputOp"
                    f" '{content.spec.name}' with no values supplied."
                )
            return list(values)
        if isinstance(content, DataOp):
            return list(content.spec.data)
        return None

    def _build_node_from_llm_op(
        self,
        llm_op_id: str,
        llm_op: LLMOp,
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        visited_node_ids: set[str],
        task_type_override: str | None = None,
        dsl_to_runtime: dict[str, list[str]] | None = None,
        runtime_nodes: dict[str, RuntimeOp] | None = None,
    ) -> RuntimeOp:
        if isinstance(llm_op, EmbeddingOp):
            return self._build_node_from_embedding_op(
                llm_op_id,
                llm_op,
                inputs_dict,
                visited_node_ids,
                graph_dict=graph_dict,
                dsl_to_runtime=dsl_to_runtime,
            )

        if isinstance(llm_op, ImageGenerationOp):
            visited_node_ids.add(llm_op_id)
            visited_node_ids.add(llm_op.content.id)
            inference_spec = {
                "num_inference_steps": 8,
                "guidance_scale": 1.0,
                "height": 1024,
                "width": 1024,
                **llm_op.spec.config.inference_spec(),
            }
            content_op = llm_op.content
            if (
                isinstance(content_op, FormatOp)
                and content_op.spec.template == "{ref0}"
                and len(content_op.inputs) == 1
            ):
                visited_node_ids.add(content_op.id)
                content_op = content_op.inputs[0]
            if isinstance(content_op, InputOp):
                items = inputs_dict.get(content_op.spec.name)
                if items is None:
                    raise ValueError(
                        f"ImageGenerationOp '{llm_op_id}' content references InputOp"
                        f" {content_op.spec.name!r} with no values supplied."
                    )
                content_data_spec = ListData(items=list(items))
                content_dependencies: list[str] = []
            else:
                self._guard_single_row_node_ref(
                    consumer_id=llm_op_id,
                    upstream_id=content_op.id,
                    upstream=content_op,
                    kind="content",
                )
                content_path = self._op_output(content_op).path
                content_data_spec = ListData(node=content_op.id, path=content_path)
                content_dependencies = [content_op.id]
            return self._create_runtime_op(
                name=llm_op_id,
                task_type="omni_text2image",
                data_spec=content_data_spec,
                model_spec=self._build_model_spec(llm_op.spec.config, "omni"),
                inference_spec=inference_spec,
                backend="omni",
                model=llm_op.spec.config.model,
                dependencies=content_dependencies or None,
                output_spec=self._build_output_spec(
                    _default_output_destination(),
                    ["results.json", "images/"],
                ),
                source_op=llm_op,
            )

        if isinstance(llm_op, LLMCompletionOp):
            # Raw completions read their prompt directly and never build a
            # chat-message graph, including when the prompt is a list-mode op.
            upstream_llm_ids: list[str] = []
        else:
            upstream_llm_ids, template_spec = self._infer_structural_messages(
                llm_op_id,
                graph_dict,
                inputs_dict,
                visited_node_ids,
                dsl_to_runtime=dsl_to_runtime,
                runtime_nodes=runtime_nodes,
            )

        if task_type_override == "data_profile":
            task_type = "data_profiling"
            backend = "data_profiling"
        else:
            task_type = task_type_override or "inference"
            backend = "vllm"

        inference_spec = llm_op.spec.config.inference_spec()
        output_spec = None

        if isinstance(llm_op, LLMChatOp) and llm_op.spec.structural_outputs:
            inference_spec["templates"] = llm_op.spec.structural_outputs
        output_enforcement = llm_op.spec.config.output_enforcement_spec()

        if isinstance(llm_op, LLMCompletionOp):
            prompt_op = llm_op.prompt
            visited_node_ids.add(prompt_op.id)
            if isinstance(prompt_op, InputOp):
                prompt_values = inputs_dict.get(prompt_op.spec.name)
                if prompt_values is None:
                    raise ValueError(
                        f"LLMCompletionOp '{llm_op_id}' prompt input "
                        f"{prompt_op.spec.name!r} has no values supplied"
                    )
                data_spec = ListData(items=list(prompt_values))
                row_dependencies: list[str] = []
            elif isinstance(prompt_op, DataOp):
                data_spec = ListData(items=list(prompt_op.spec.data))
                row_dependencies = []
            else:
                if not (
                    isinstance(prompt_op, LambdaOp)
                    or self._op_output(prompt_op).one_item_per_row
                ):
                    raise ValueError(
                        f"LLMCompletionOp '{llm_op_id}' prompt upstream"
                        f" '{prompt_op.id}' ({type(prompt_op).__name__}) does"
                        " not produce one prompt string per row"
                    )
                prompt_path = self._op_output(prompt_op).path
                data_spec = ListData(node=prompt_op.id, path=prompt_path)
                row_dependencies = [prompt_op.id]
            return self._create_runtime_op(
                name=llm_op_id,
                task_type=task_type,
                data_spec=data_spec,
                model_spec=self._build_model_spec(
                    llm_op.spec.config, backend, revision=llm_op.model_revision
                ),
                inference_spec={**inference_spec, "apply_chat_template": False},
                output_enforcement=output_enforcement,
                backend=backend,
                model=llm_op.spec.config.model,
                dependencies=row_dependencies if row_dependencies else None,
                output_spec=output_spec,
                condition=None,
                skip_when_all_inputs_empty=bool(row_dependencies),
                source_op=llm_op,
            )

        if isinstance(llm_op, RowwiseChatOp) and llm_op.spec.rowwise_template:
            rowwise_spec, row_dependencies = self._rowwise_data_spec(
                llm_op_id=llm_op_id,
                llm_op=llm_op,
                upstream_llm_ids=upstream_llm_ids,
                graph_dict=graph_dict,
                inputs_dict=inputs_dict,
                dsl_to_runtime=dsl_to_runtime,
            )
            if isinstance(llm_op, LLMChatOp):
                self._attach_rowwise_seed(
                    rowwise_spec,
                    llm_op_id=llm_op_id,
                    llm_op=llm_op,
                    dependencies=row_dependencies,
                    graph_dict=graph_dict,
                    inputs_dict=inputs_dict,
                    visited_node_ids=visited_node_ids,
                )
            return self._create_runtime_op(
                name=llm_op_id,
                task_type=task_type,
                data_spec=rowwise_spec,
                model_spec=self._build_model_spec(
                    llm_op.spec.config, backend, revision=llm_op.model_revision
                ),
                inference_spec=inference_spec,
                output_enforcement=output_enforcement,
                backend=backend,
                model=llm_op.spec.config.model,
                dependencies=row_dependencies if row_dependencies else None,
                output_spec=output_spec,
                condition=self._row_condition(
                    llm_op.spec.condition if isinstance(llm_op, LLMChatOp) else None,
                    output_row_count(llm_op, inputs_dict, graph_dict) or 1,
                    graph_dict,
                    inputs_dict,
                    dsl_to_runtime,
                ),
                skip_when_all_inputs_empty=True,
                source_op=llm_op,
            )

        if isinstance(llm_op, LLMChatOp) and llm_op.spec.aggregate_table:
            aggregate_spec, aggregate_dependencies = self._aggregate_data_spec(
                llm_op_id=llm_op_id,
                llm_op=llm_op,
                template_spec=template_spec,
                upstream_llm_ids=upstream_llm_ids,
                graph_dict=graph_dict,
                inputs_dict=inputs_dict,
                dsl_to_runtime=dsl_to_runtime,
            )
            return self._create_runtime_op(
                name=llm_op_id,
                task_type=task_type,
                data_spec=aggregate_spec,
                model_spec=self._build_model_spec(
                    llm_op.spec.config, backend, revision=llm_op.model_revision
                ),
                inference_spec=inference_spec,
                output_enforcement=output_enforcement,
                backend=backend,
                model=llm_op.spec.config.model,
                dependencies=aggregate_dependencies if aggregate_dependencies else None,
                output_spec=output_spec,
                condition=self._row_condition(
                    llm_op.spec.condition if isinstance(llm_op, LLMChatOp) else None,
                    output_row_count(llm_op, inputs_dict, graph_dict) or 1,
                    graph_dict,
                    inputs_dict,
                    dsl_to_runtime,
                ),
                source_op=llm_op,
            )

        default_dependencies: list[str] | None = None
        if task_type != "data_profile":
            merged_dependencies: list[str] = []
            seen_deps: set[str] = set()
            for dep in [
                *upstream_llm_ids,
                *self._collect_graph_template_dependencies(template_spec),
            ]:
                if dep in seen_deps:
                    continue
                seen_deps.add(dep)
                merged_dependencies.append(dep)
            default_dependencies = merged_dependencies or None
        return self._create_runtime_op(
            name=llm_op_id,
            task_type=task_type,
            data_spec=GraphTemplateData(
                type=DataType.GRAPH_TEMPLATE, template=template_spec
            ),
            model_spec=self._build_model_spec(
                llm_op.spec.config, backend, revision=llm_op.model_revision
            ),
            inference_spec=inference_spec,
            output_enforcement=output_enforcement,
            backend=backend,
            model=llm_op.spec.config.model,
            dependencies=default_dependencies,
            output_spec=output_spec,
            condition=self._row_condition(
                llm_op.spec.condition if isinstance(llm_op, LLMChatOp) else None,
                output_row_count(llm_op, inputs_dict, graph_dict) or 1,
                graph_dict,
                inputs_dict,
                dsl_to_runtime,
            ),
            source_op=llm_op,
        )

    def _api_request_headers(
        self, llm_op_id: str, api_config: ApiConfig, url: str
    ) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if is_api_origin_trusted(url):
            server_token = resolve_api_credential(url)
            if not server_token:
                raise ValueError(
                    f"LLMChatOp '{llm_op_id}' API mode targets trusted endpoint "
                    f"{url} but no PAT is configured; set LUMILAKE_RUNTIME_TOKEN."
                )
            headers["Authorization"] = _API_CREDENTIAL_PLACEHOLDER
        elif api_config.authorization:
            headers["Authorization"] = _API_CREDENTIAL_PLACEHOLDER
        else:
            raise ValueError(
                f"LLMChatOp '{llm_op_id}' API mode targets untrusted endpoint "
                f"{url}; supply config.api.authorization or add its origin to "
                "LUMILAKE_API_TRUSTED_ORIGINS."
            )
        return headers

    def _build_api_llm_op(
        self,
        *,
        llm_op_id: str,
        llm_op: LLMOp,
        api_config: ApiConfig,
        template_spec: GraphTemplate,
        upstream_llm_ids: list[str],
        output_spec: dict[str, Any] | None,
        condition: dict[str, str] | None,
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        dsl_to_runtime: dict[str, list[str]] | None = None,
        visited_node_ids: set[str],
    ) -> list[RuntimeOp]:
        """Dispatch an API LLM op to its row-wise, aggregate or plain builder."""
        if isinstance(llm_op, RowwiseChatOp) and llm_op.spec.rowwise_template:
            return self._build_api_rowwise_op(
                llm_op_id=llm_op_id,
                llm_op=llm_op,
                api_config=api_config,
                upstream_llm_ids=upstream_llm_ids,
                output_spec=output_spec,
                condition=condition,
                graph_dict=graph_dict,
                inputs_dict=inputs_dict,
                dsl_to_runtime=dsl_to_runtime,
                visited_node_ids=visited_node_ids,
            )
        if isinstance(llm_op, LLMChatOp) and llm_op.spec.aggregate_table:
            return self._build_api_aggregate_op(
                llm_op_id=llm_op_id,
                llm_op=llm_op,
                api_config=api_config,
                template_spec=template_spec,
                upstream_llm_ids=upstream_llm_ids,
                output_spec=output_spec,
                condition=condition,
                graph_dict=graph_dict,
                inputs_dict=inputs_dict,
                dsl_to_runtime=dsl_to_runtime,
            )
        merged_dependencies: list[str] = []
        seen_deps: set[str] = set()
        for dep in [
            *upstream_llm_ids,
            *self._collect_graph_template_dependencies(template_spec),
        ]:
            if dep in seen_deps:
                continue
            seen_deps.add(dep)
            merged_dependencies.append(dep)
        return self._build_api_task(
            llm_op_id=llm_op_id,
            llm_op=llm_op,
            api_config=api_config,
            data_spec=GraphTemplateData(
                type=DataType.GRAPH_TEMPLATE, template=template_spec
            ),
            dependencies=merged_dependencies or None,
            output_spec=output_spec,
            condition=condition,
            graph_dict=graph_dict,
            inputs_dict=inputs_dict,
            dsl_to_runtime=dsl_to_runtime,
        )

    def _build_api_task(
        self,
        *,
        llm_op_id: str,
        llm_op: LLMOp,
        api_config: ApiConfig,
        data_spec: DataSpecModel,
        dependencies: list[str] | None,
        output_spec: dict[str, Any] | None,
        condition: dict[str, str] | None,
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        dsl_to_runtime: dict[str, list[str]] | None,
        skip_when_all_inputs_empty: bool = False,
    ) -> list[RuntimeOp]:
        """Build the single FlowMesh ``api`` task for an externally-hosted LLM:
        the data_spec matches the local path, and the executor substitutes each
        row's rendered messages into the ``{{prompt}}`` body placeholder."""
        model = llm_op.spec.config.resolved_model()
        url = api_config.url or envs.LUMILAKE_API_DEFAULT_URL
        if llm_op.spec.config.num_beams is not None:
            raise ValueError(
                f"LLMChatOp '{llm_op_id}' num_beams is available only for local "
                "vLLM generation, not API mode."
            )
        headers = self._api_request_headers(llm_op_id, api_config, url)
        body: dict[str, Any] = {"model": model, "messages": "{{prompt}}"}
        body.update(llm_op.spec.config.inference_spec())
        if isinstance(llm_op, LLMChatOp) and llm_op.spec.structural_outputs is not None:
            if isinstance(llm_op.spec.structural_outputs, dict):
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "structural_outputs",
                        "schema": llm_op.spec.structural_outputs,
                        "strict": True,
                    },
                }
            else:
                raise ValueError(
                    "api mode takes structural_outputs as a JSON-schema object; got"
                    f" {type(llm_op.spec.structural_outputs).__name__}"
                )
        api_output_enforcement = llm_op.spec.config.output_enforcement_spec()
        api_spec: dict[str, Any] = {
            "method": "POST",
            "url": url,
            "headers": dict(headers),
            "json": body,
            "response": {
                "parse_json": True,
                "return_body": True,
                "raise_for_status": True,
            },
            "timeout_sec": (
                envs.LUMILAKE_HTTP_TIMEOUT_SECONDS
                if api_config.timeout_sec is None
                else api_config.timeout_sec
            ),
        }
        if api_config.retries is not None:
            api_spec["retries"] = api_config.retries
        if api_config.concurrency is not None:
            api_spec["concurrency"] = api_config.concurrency
        return [
            self._create_runtime_op(
                name=llm_op_id,
                task_type="api",
                data_spec=data_spec,
                model_spec={},
                inference_spec={},
                api_spec=api_spec,
                output_enforcement=api_output_enforcement,
                backend="api",
                model=model,
                dependencies=dependencies,
                output_spec=output_spec,
                condition=self._row_condition(
                    condition,
                    output_row_count(llm_op, inputs_dict, graph_dict) or 1,
                    graph_dict,
                    inputs_dict,
                    dsl_to_runtime,
                ),
                skip_when_all_inputs_empty=skip_when_all_inputs_empty,
                source_op=llm_op,
            )
        ]

    def _rowwise_data_spec(
        self,
        *,
        llm_op_id: str,
        llm_op: RowwiseChatOp,
        upstream_llm_ids: list[str],
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        dsl_to_runtime: dict[str, list[str]] | None,
    ) -> tuple[DataFrame, list[str]]:
        """Build the dataframe data_spec for a rowwise LLMChatOp, shared by the
        local and API paths."""
        if llm_op.spec.rowwise_template is None:
            raise ValueError(f"LLMChatOp {llm_op_id} has no rowwise_template")
        columns: list[Column] = []
        dependencies = list(upstream_llm_ids) if upstream_llm_ids else []
        row_counts: dict[str, int] = {}
        for column in llm_op.spec.rowwise_columns or []:
            upstream = (
                None
                if isinstance(column, LiteralColumn)
                else graph_dict.get(column.node)
            )
            count = self._pairing_row_count(column, upstream, inputs_dict, graph_dict)
            if count is not None and count > 1:
                row_counts[column.label] = count
            if isinstance(column, LiteralColumn):
                columns.append(Column(label=column.label, data=column.data))
                continue
            if column.path is None and not isinstance(upstream, (InputOp, DataOp)):
                raise ValueError(
                    f"Column '{column.label}' of consumer '{llm_op_id}' references node"
                    f" '{column.node}' without a path; only InputOp and DataOp refs may"
                    " omit it."
                )
            self._guard_marked_column(
                consumer_id=llm_op_id,
                label=column.label,
                upstream=upstream,
            )
            columns.append(
                self._node_ref_column(
                    consumer_id=llm_op_id,
                    column=column,
                    upstream=upstream,
                    inputs_dict=inputs_dict,
                )
            )
            # A literal-backed column has no runtime node to depend on.
            if column.node not in dependencies and not isinstance(
                upstream, (InputOp, DataOp)
            ):
                dependencies.append(column.node)
        if not columns:
            raise ValueError(f"LLMChatOp {llm_op_id} has empty rowwise_columns")
        if len(set(row_counts.values())) > 1:
            raise ValueError(
                f"LLMChatOp '{llm_op_id}' binds rowwise_columns of different row counts"
                f" ({row_counts}); every multi-row column must carry the same number of"
                " rows."
            )
        messages = [
            Message(role="system", content=system_msg)
            for system_msg in llm_op.spec.system_messages or []
        ]
        messages.append(Message(role="user", content=llm_op.spec.rowwise_template))
        return (
            DataFrame(type=DataType.DATAFRAME, columns=columns, messages=messages),
            dependencies,
        )

    def _attach_rowwise_seed(
        self,
        data_spec: DataFrame,
        *,
        llm_op_id: str,
        llm_op: LLMChatOp,
        dependencies: list[str],
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        visited_node_ids: set[str],
    ) -> None:
        """Bind a rowwise op's per-row seed column as the task's ``seeds``."""
        seed = llm_op.spec.rowwise_seed
        if seed is None:
            return
        if not isinstance(seed, NodeRead):
            raise ValueError(
                f"LLMChatOp {llm_op_id} rowwise_seed is still a key form; it reaches"
                " a chat only as the column the parser lowered it to"
            )
        node_ref = seed.node
        path = seed.path
        upstream = graph_dict.get(node_ref)
        if upstream is None:
            raise ValueError(
                f"LLMChatOp {llm_op_id} rowwise_seed references unknown node"
                f" '{node_ref}'"
            )
        # The seed's producer feeds no chat message, so the graph traversal
        # never reaches it on its own.
        visited_node_ids.add(node_ref)
        self._guard_marked_column(
            consumer_id=llm_op_id,
            label="rowwise_seed",
            upstream=upstream,
        )
        if isinstance(upstream, InputOp):
            self._inline_seed_values(
                data_spec,
                llm_op_id=llm_op_id,
                values=inputs_dict.get(upstream.spec.name),
                path=path,
            )
            return
        if isinstance(upstream, DataOp):
            self._inline_seed_values(
                data_spec, llm_op_id=llm_op_id, values=upstream.spec.data, path=path
            )
            return
        if not _emits_one_seed_per_row(upstream):
            raise ValueError(
                f"LLMChatOp {llm_op_id} rowwise_seed references '{node_ref}'"
                f" ({type(upstream).__name__}), which does not emit one value"
                " per row; the seed must come from a LambdaOp, a local per-row"
                " LLMChatOp with structural_outputs, or a literal input"
            )
        if node_ref not in dependencies:
            dependencies.append(node_ref)
        data_spec.seeds = NodeRead(
            node=node_ref,
            path=self._op_output(upstream).read_value(
                path, f"LLMChatOp {llm_op_id} rowwise_seed"
            ),
        )

    @staticmethod
    def _inline_seed_values(
        data_spec: DataFrame,
        *,
        llm_op_id: str,
        values: list[str] | None,
        path: str,
    ) -> None:
        """Bind a literal input or data op as a literal ``seeds`` list; it
        never materializes a runtime envelope, so no path can drill it."""
        if values is None:
            raise ValueError(
                f"LLMChatOp {llm_op_id} rowwise_seed references an input with no"
                " values supplied"
            )
        if path:
            raise ValueError(
                f"LLMChatOp {llm_op_id} rowwise_seed references a literal source"
                f" with drill path '{path}'; a literal seed source takes no path"
            )
        data_spec.seeds = [_literal_seed(value, llm_op_id) for value in values]

    def _aggregate_data_spec(
        self,
        *,
        llm_op_id: str,
        llm_op: LLMChatOp,
        template_spec: GraphTemplate,
        upstream_llm_ids: list[str],
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        dsl_to_runtime: dict[str, list[str]] | None,
    ) -> tuple[GraphTemplateData, list[str]]:
        """Build the graph_template data_spec for an aggregate LLMChatOp,
        shared by the local and API paths."""
        base_columns = template_spec.columns
        base_messages = template_spec.options.format.messages
        base_steps = template_spec.options.format.steps or []
        table_columns: list[Column] = []
        dependencies = list(upstream_llm_ids) if upstream_llm_ids else []
        for column in llm_op.spec.aggregate_table or []:
            if not isinstance(column, NodeColumn):
                continue
            upstream = graph_dict.get(column.node)
            if column.path is None and not isinstance(upstream, (InputOp, DataOp)):
                raise ValueError(
                    f"Column '{column.label}' of consumer '{llm_op_id}' references node"
                    f" '{column.node}' without a path; only InputOp and DataOp refs may"
                    " omit it."
                )
            self._guard_marked_column(
                consumer_id=llm_op_id,
                label=column.label,
                upstream=upstream,
            )
            table_columns.append(
                self._node_ref_column(
                    consumer_id=llm_op_id,
                    column=column,
                    upstream=upstream,
                    inputs_dict=inputs_dict,
                )
            )
            # A literal-backed column has no runtime node to depend on.
            if column.node not in dependencies and not isinstance(
                upstream, (InputOp, DataOp)
            ):
                dependencies.append(column.node)
        for dep in self._collect_graph_template_dependencies(template_spec):
            if dep not in dependencies:
                dependencies.append(dep)

        merged_columns = [
            *base_columns,
            Column(
                label="df",
                data=DataFrame(type=DataType.DATAFRAME, columns=table_columns),
            ),
        ]
        merged_column_labels = {
            col.label for col in merged_columns if col.label is not None
        }
        rendered_steps: list[FormatStep] = []
        for step in base_steps:
            arguments = step.arguments.copy()
            existing_labels = {
                arg.label for arg in arguments if isinstance(arg, FormatArgument)
            }
            if step.template is not None:
                placeholder_labels = {
                    match.group(1)
                    for match in re.finditer(
                        r"\{([A-Za-z_][A-Za-z0-9_]*)\}", step.template
                    )
                }
                for label in sorted(placeholder_labels):
                    if label in existing_labels:
                        continue
                    if label not in merged_column_labels:
                        continue
                    arguments.append(FormatArgument(label=label, value=label))
            rendered_steps.append(step.model_copy(update={"arguments": arguments}))

        data_spec = GraphTemplateData(
            type=DataType.GRAPH_TEMPLATE,
            template=GraphTemplate(
                name="format",
                columns=merged_columns,
                options=TemplateOptions(
                    format=FormatConfig(
                        messages=base_messages,
                        steps=rendered_steps or None,
                    )
                ),
            ),
        )
        return data_spec, dependencies

    def _build_api_rowwise_op(
        self,
        *,
        llm_op_id: str,
        llm_op: RowwiseChatOp,
        api_config: ApiConfig,
        upstream_llm_ids: list[str],
        output_spec: dict[str, Any] | None,
        condition: dict[str, str] | None,
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        dsl_to_runtime: dict[str, list[str]] | None = None,
        visited_node_ids: set[str],
    ) -> list[RuntimeOp]:
        """Build the single API task for a rowwise LLMChatOp: rows are resolved
        by the executor from upstream results, so the op emits one runtime task
        whose data_spec matches the local rowwise path."""
        data_spec, dependencies = self._rowwise_data_spec(
            llm_op_id=llm_op_id,
            llm_op=llm_op,
            upstream_llm_ids=upstream_llm_ids,
            graph_dict=graph_dict,
            inputs_dict=inputs_dict,
            dsl_to_runtime=dsl_to_runtime,
        )
        if isinstance(llm_op, LLMChatOp):
            self._attach_rowwise_seed(
                data_spec,
                llm_op_id=llm_op_id,
                llm_op=llm_op,
                dependencies=dependencies,
                graph_dict=graph_dict,
                inputs_dict=inputs_dict,
                visited_node_ids=visited_node_ids,
            )
        return self._build_api_task(
            llm_op_id=llm_op_id,
            llm_op=llm_op,
            api_config=api_config,
            data_spec=data_spec,
            dependencies=dependencies or None,
            output_spec=output_spec,
            condition=condition,
            graph_dict=graph_dict,
            inputs_dict=inputs_dict,
            dsl_to_runtime=dsl_to_runtime,
            skip_when_all_inputs_empty=True,
        )

    def _build_api_aggregate_op(
        self,
        *,
        llm_op_id: str,
        llm_op: LLMChatOp,
        api_config: ApiConfig,
        template_spec: GraphTemplate,
        upstream_llm_ids: list[str],
        output_spec: dict[str, Any] | None,
        condition: dict[str, str] | None,
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        dsl_to_runtime: dict[str, list[str]] | None = None,
    ) -> list[RuntimeOp]:
        """Build the single API task for an aggregate LLMChatOp: the data_spec
        matches the local aggregate path, and rows are resolved by the executor
        from upstream results."""
        data_spec, aggregate_dependencies = self._aggregate_data_spec(
            llm_op_id=llm_op_id,
            llm_op=llm_op,
            template_spec=template_spec,
            upstream_llm_ids=upstream_llm_ids,
            graph_dict=graph_dict,
            inputs_dict=inputs_dict,
            dsl_to_runtime=dsl_to_runtime,
        )
        return self._build_api_task(
            llm_op_id=llm_op_id,
            llm_op=llm_op,
            api_config=api_config,
            data_spec=data_spec,
            dependencies=aggregate_dependencies or None,
            output_spec=output_spec,
            condition=condition,
            graph_dict=graph_dict,
            inputs_dict=inputs_dict,
            dsl_to_runtime=dsl_to_runtime,
        )

    @register(LLMOp, Phase.LLM)
    def _lower_llm(self, op: LLMOp, ctx: LoweringContext) -> LoweringResult | None:
        """Lower an LLM op, through the API task when it targets an external
        endpoint and through the local inference task otherwise."""
        if isinstance(op, RowwiseChatOp):
            self._mark_literal_column_producers_visited(
                op.spec.rowwise_columns, ctx.visited
            )
        if isinstance(op, LLMChatOp):
            self._mark_literal_column_producers_visited(
                op.spec.aggregate_table, ctx.visited
            )
        if op.spec.config.api is not None:
            upstream_llm_ids, template_spec = self._infer_structural_messages(
                op.id,
                ctx.graph_dict,
                ctx.inputs_dict,
                ctx.visited,
                dsl_to_runtime=ctx.dsl_to_runtime,
                runtime_nodes=ctx.nodes,
                api_mode=True,
            )
            runtime_ops = self._build_api_llm_op(
                llm_op_id=op.id,
                llm_op=op,
                api_config=op.spec.config.api,
                template_spec=template_spec,
                upstream_llm_ids=upstream_llm_ids,
                output_spec=None,
                condition=op.spec.condition if isinstance(op, LLMChatOp) else None,
                graph_dict=ctx.graph_dict,
                inputs_dict=ctx.inputs_dict,
                dsl_to_runtime=ctx.dsl_to_runtime,
                visited_node_ids=ctx.visited,
            )
        else:
            node = self._build_node_from_llm_op(
                op.id,
                op,
                ctx.graph_dict,
                ctx.inputs_dict,
                ctx.visited,
                task_type_override=ctx.task_type_override,
                dsl_to_runtime=ctx.dsl_to_runtime,
                runtime_nodes=ctx.nodes,
            )
            node = self._memo_decision(node, ctx.workflow_reuse)
            reusable = isinstance(op, LLMCompletionOp) or (
                isinstance(op, RowwiseChatOp)
                and op.spec.rowwise_template is not None
                and not op.spec.return_history
            )
            if isinstance(node.memo, MemoFingerprint):
                if reusable:
                    return self._memo_trio(op, node, ctx)
                node = node.model_copy(update={"memo": ReuseIneligible.MODEL_SHAPE})
            runtime_ops = [node]
        return LoweringResult(nodes=runtime_ops)

    def _memo_trio(
        self, op: LLMOp, node: RuntimeOp, ctx: LoweringContext
    ) -> LoweringResult:
        """The reuse lookup, the model node on the misses, and the merge that
        keeps the op's public ID as its one producer."""
        lookup_id = f"{op.id}__memo"
        infer_id = f"{op.id}__infer"
        if {lookup_id, infer_id} & (ctx.graph_dict.keys() | ctx.nodes.keys()):
            raise ValueError(f"{op.id}: reuse nodes {lookup_id!r}, {infer_id!r} clash")
        spec = node.data_spec
        plan: list[ColumnPlanEntry] = []
        gate = [node.condition["node"]] if node.condition else []
        whole_output = paths.VALUE_WHOLE_OUTPUT.as_dotted()
        if isinstance(spec, ListData):
            plan.append(_memo_entry("prompt", spec.node, spec.path, values=spec.items))
            update: dict[str, Any] = {
                "items": None,
                "node": lookup_id,
                "path": whole_output,
            }
        elif isinstance(spec, DataFrame):
            for column in spec.columns:
                literal = (
                    column.data.items if isinstance(column.data, ListData) else None
                )
                plan.append(
                    _memo_entry(
                        column.label or "", column.node, column.path, values=literal
                    )
                )
            seeds = spec.seeds
            if isinstance(seeds, NodeRead):
                plan.append(_memo_entry("seed", seeds.node, seeds.path, role=SEED_ROLE))
            elif seeds is not None:
                plan.append(
                    _memo_entry("seed", None, None, values=seeds, role=SEED_ROLE)
                )
            lookup_seeds = seeds
            if seeds:
                lookup_seeds = NodeRead(
                    node=lookup_id, path=paths.VALUE_ITEMS.seed.as_dotted()
                )
            update = {
                "columns": [
                    Column(
                        label=column.label,
                        node=lookup_id,
                        path=f"{whole_output}.{column.label}",
                    )
                    for column in spec.columns
                ],
                "seeds": lookup_seeds,
            }
        else:
            raise ValueError(f"{op.id}: reuse cannot read a {type(spec).__name__}")
        whole = isinstance(spec, ListData)
        shape = MemoModel(
            helper=MemoHelper.LOOKUP,
            whole=whole,
            sampled=node.samples,
            seed=node.inference_spec.get("seed"),
        )
        lookup = self._create_runtime_op(
            name=lookup_id,
            task_type=PYTHON_TASK_TYPE,
            data_spec=PythonData(memo=shape, plan=plan),
            model_spec={},
            inference_spec={},
            backend=python_step.BACKEND,
            model="",
            dependencies=list(dict.fromkeys([*node.dependencies, *gate])),
            condition=node.condition,
            source_op=op,
        ).model_copy(update={"memo": node.memo})
        infer = node.model_copy(
            update={
                "node_id": infer_id,
                "data_spec": spec.model_copy(update=update),
                "dependencies": (lookup_id, *gate),
                "skip_when_all_inputs_empty": True,
                "memo": ReuseIneligible.UNSUPPORTED,
            }
        )
        stages = [
            ColumnPlanEntry(kind=PlanKind.STAGE, node=stage_id)
            for stage_id in (lookup_id, infer_id)
        ]
        merge = lookup.model_copy(
            update={
                "node_id": op.id,
                "data_spec": PythonData(
                    memo=MemoModel(helper=MemoHelper.MERGE, whole=whole), plan=stages
                ),
                "dependencies": (lookup_id, infer_id, *gate),
            }
        )
        self._memoized.add(op.id)
        built = {lookup_id: [lookup_id], infer_id: [infer_id]}
        return LoweringResult(nodes=[lookup, infer, merge], built=built)

    def _infer_structural_messages(
        self,
        llm_op_id: str,
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        visited_node_ids: set[str],
        dsl_to_runtime: dict[str, list[str]] | None = None,
        runtime_nodes: dict[str, RuntimeOp] | None = None,
        api_mode: bool = False,
    ) -> tuple[list[str], GraphTemplate]:
        target_llm_op = graph_dict[llm_op_id]
        assert isinstance(target_llm_op, LLMOp), "Target op must be an LLMOp"
        upstream_llm_ids: set[str] = set()

        columns: dict[str, Column] = {}
        steps: dict[
            str,
            tuple[
                str,
                Sequence[FormatArgument | str | list[Message]],
                bool,
            ],
        ] = {}

        ancestor_buffer: dict[str, list[str | tuple[Roles, str]]] = {}
        ancestor_row_counts: dict[str, int] = {}

        def _unwrap_msg(msg: str | tuple[Roles, str]):
            return msg[1] if isinstance(msg, tuple) else msg

        def _trace_ancestors(op: Op) -> list[str | tuple[Roles, str]]:
            if op.id in ancestor_buffer:
                return ancestor_buffer[op.id]
            visited_node_ids.add(op.id)

            if isinstance(op, LLMOp):
                assert (
                    op.id != target_llm_op.id
                ), "Encountered starting LLMOp again unexpectedly"
                is_api_ancestor = is_api_task(op)
                output = self._op_output(op)
                if op.id not in upstream_llm_ids:
                    upstream_llm_ids.add(op.id)
                    if not is_api_ancestor:
                        row_count = output.row_count
                        if row_count is not None and row_count > 1:
                            if api_mode or not output.one_item_per_row:
                                raise ValueError(
                                    f"LLMOp '{llm_op_id}' consumes '{op.id}', which"
                                    " produces multiple rows; a message column"
                                    " binds row-wise only from a plain local"
                                    " LLMChatOp into a local consumer, so wiring"
                                    " this node to the single unsuffixed output"
                                    " would silently drop every row but the first."
                                )
                            ancestor_row_counts[op.id] = row_count
                    if isinstance(op, RowwiseChatOp) and op.spec.return_history:
                        if is_api_ancestor:
                            prior = self._api_prior_prompt(op, inputs_dict)
                            if prior is None:
                                raise ValueError(
                                    f"LLMChatOp '{llm_op_id}' consumes '{op.id}',"
                                    " which has return_history and a runtime-derived"
                                    " prior prompt. API mode cannot inline that"
                                    " prompt at build time, and an API task result"
                                    " carries no metadata.prompt at dispatch time,"
                                    " so the history cannot be reconstructed. Use a"
                                    " literal prior prompt, or keep this op local."
                                )
                            columns[f"{op.id}_context"] = Column(
                                data=ListData(items=prior)
                            )
                        else:
                            columns[f"{op.id}_context"] = Column(
                                node=op.id, path=paths.ITEMS.metadata.prompt.as_dotted()
                            )
                    columns[f"{op.id}_output"] = Column(node=op.id, path=output.path)

                if isinstance(op, RowwiseChatOp) and op.spec.return_history:
                    ancestor_buffer[op.id] = [
                        f"{op.id}_context",
                        (Roles.ASSISTANT, f"{op.id}_output"),
                    ]
                else:
                    ancestor_buffer[op.id] = [(Roles.ASSISTANT, f"{op.id}_output")]

            elif isinstance(op, InputOp):
                if op.id not in columns:
                    columns[op.id] = Column(
                        data=ListData(items=inputs_dict[op.spec.name])
                    )
                    if len(inputs_dict[op.spec.name]) > 1:
                        ancestor_row_counts[op.id] = len(inputs_dict[op.spec.name])
                self._guard_marked_column(
                    consumer_id=llm_op_id,
                    label=op.spec.name,
                    upstream=op,
                )
                ancestor_buffer[op.id] = [(Roles.USER, op.id)]

            elif isinstance(op, DataOp):
                if op.id not in columns:
                    columns[op.id] = Column(data=ListData(items=op.spec.data))
                ancestor_buffer[op.id] = [(Roles.USER, op.id)]

            elif isinstance(op, MessageOp):
                ancestor_buffer[op.id] = []
                for message in op.resolved():
                    if isinstance(message.content, str):
                        ancestor_buffer[op.id].append(
                            (Roles(message.role), message.content)
                        )
                    else:
                        input_messages = _trace_ancestors(message.content)
                        preserve_roles = (
                            isinstance(message.content, RowwiseChatOp)
                            and message.content.spec.return_history
                        )
                        for packed_msg in input_messages:
                            if isinstance(packed_msg, str):
                                ancestor_buffer[op.id].append(
                                    (Roles(message.role), packed_msg)
                                )
                                continue
                            role, msg = packed_msg
                            if preserve_roles:
                                ancestor_buffer[op.id].append((role, msg))
                                continue
                            assert role == Roles.USER, (
                                "MessageOp overwrites messages whose role is not USER."
                                " Please check if this is intended."
                            )
                            ancestor_buffer[op.id].append((Roles(message.role), msg))

            elif isinstance(op, FormatOp):
                if op.format_kwargs:
                    assert (
                        len(op.inputs) >= 1
                    ), "FormatOp should have at least one input"
                # A field-referenced input binds a column (value.items.value.<field>)
                # and runs as its own python step; it must not also be traced into
                # the message chain as an inline function step. But an input read
                # both by field and as a whole item still needs tracing for the
                # whole-item kwarg, so only skip it when every reference is a field.
                field_ref_ids = {op.format_kwargs[k].id for k in op.spec.format_paths}
                whole_ref_ids = {
                    op.format_kwargs[k].id
                    for k in op.format_kwargs
                    if k not in op.spec.format_paths
                }
                skip_trace_ids = field_ref_ids - whole_ref_ids
                message_labels = {
                    inp_op.id: _trace_ancestors(inp_op)
                    for inp_op in op.inputs
                    if inp_op.id not in skip_trace_ids
                }
                # A field-referenced InputOp is projected server-side into a
                # literal column and never materializes a runtime node; mark it
                # visited so the traversal does not treat it as orphaned.
                for field_ref_id in field_ref_ids:
                    if isinstance(graph_dict.get(field_ref_id), InputOp):
                        visited_node_ids.add(field_ref_id)
                multi = [
                    (len(msgs), inp_id, msgs)
                    for inp_id, msgs in message_labels.items()
                    if len(msgs) != 1
                ]
                assert all(len(msgs) == 1 for msgs in message_labels.values()), (
                    "FormatOp inputs should each resolve to a single message, but got"
                    f" multiple in {op.id}: {multi}"
                )
                template = op.spec.template
                format_kwargs = []
                for k, v in op.format_kwargs.items():
                    field_path = op.spec.format_paths.get(k)
                    if field_path:
                        upstream = graph_dict.get(v.id)
                        if isinstance(upstream, InputOp):
                            values = inputs_dict.get(upstream.spec.name)
                            if values is None:
                                raise ValueError(
                                    f"FormatOp '{op.id}' references InputOp"
                                    f" '{upstream.spec.name}' with field path"
                                    f" '{field_path}' but no values were supplied for"
                                    " that input."
                                )
                            label = f"ref_{op.id}_{k}"
                            projected = self._project_input_field(
                                values, field_path, upstream.spec.name
                            )
                            columns[label] = Column(
                                label=label, data=ListData(items=projected)
                            )
                            if len(projected) > 1:
                                ancestor_row_counts[label] = len(projected)
                        else:
                            label = f"ref_{op.id}_{k}"
                            node_column = NodeColumn(
                                label=label, node=v.id, path=field_path
                            )
                            columns[label] = self._node_ref_column(
                                consumer_id=llm_op_id,
                                column=node_column,
                                upstream=upstream,
                                inputs_dict=inputs_dict,
                            )
                            node_rows = self._pairing_row_count(
                                node_column, upstream, inputs_dict, graph_dict
                            )
                            if node_rows is not None and node_rows > 1:
                                ancestor_row_counts[label] = node_rows
                        format_kwargs.append(FormatArgument(label=k, value=label))
                    else:
                        format_kwargs.append(
                            FormatArgument(
                                label=k, value=_unwrap_msg(message_labels[v.id][0])
                            )
                        )
                label = f"format_{op.id}"
                steps[label] = (template, format_kwargs, False)
                ancestor_buffer[op.id] = [(Roles.USER, label)]

            elif isinstance(op, LambdaOp):
                if op.spec.image is not None or op.spec.gpu is not None:
                    raise ValueError(
                        f"LLMOp '{llm_op_id}' consumes LambdaOp '{op.id}' that asks for"
                        " an image or GPUs through its message chain; such a LambdaOp"
                        " always runs as its own FlowMesh python task, so read it"
                        " through a node column (rowwise_columns / aggregate_table)"
                        " instead."
                    )
                if op.spec.mode is not PythonMode.ROW:
                    raise ValueError(
                        f"LLMOp '{llm_op_id}' consumes the {op.spec.mode.value}-mode"
                        f" LambdaOp '{op.id}' through its message chain; a list, "
                        "aligned, expand or reduce Lambda must be read through a node"
                        " column (rowwise_columns / aggregate_table)."
                    )
                message_labels = {
                    inp_op.id: _trace_ancestors(inp_op) for inp_op in op.inputs
                }

                def _resolve_literal_label(label: str) -> str | None:
                    col = columns.get(label)
                    if col is not None:
                        data = col.data
                        if (
                            isinstance(data, ListData)
                            and isinstance(data.items, list)
                            and len(data.items) == 1
                        ):
                            return str(data.items[0])
                        return None
                    step = steps.get(label)
                    if step is None:
                        return label
                    template, kwargs, is_function = step
                    if is_function:
                        return None
                    resolved_kwargs: dict[str, str] = {}
                    for kwarg in kwargs:
                        if not isinstance(kwarg, FormatArgument):
                            return None
                        value = _resolve_literal_label(kwarg.value)
                        if value is None:
                            return None
                        resolved_kwargs[kwarg.label] = value
                    return template.format(**resolved_kwargs)

                literal_args: list[str] = []
                # Submitted code is never called here; it stays a function step.
                can_evaluate = not isinstance(op.fn, SubmittedFunction)
                for inp_op in op.inputs:
                    msgs = message_labels[inp_op.id]
                    if len(msgs) != 1:
                        can_evaluate = False
                        break
                    value = _resolve_literal_label(_unwrap_msg(msgs[0]))
                    if value is None:
                        can_evaluate = False
                        break
                    literal_args.append(value)
                if can_evaluate:
                    label = f"lambda_{op.id}"
                    # List-mode LambdaOps raise above, so this call is row-mode. A row
                    # step decodes its values, so these literals are decoded here to
                    # match.
                    row_fn = cast(RowLambdaFn, op.fn)
                    row = tuple(lambda_task_helpers.decode(v) for v in literal_args)
                    columns[label] = Column(
                        data=ListData(items=[lambda_task_helpers.text(row_fn(row))])
                    )
                    ancestor_buffer[op.id] = [(Roles.USER, label)]
                else:
                    if api_mode:
                        raise ValueError(
                            f"LLMChatOp '{llm_op_id}' API mode cannot render message"
                            f" step '{op.id}': a Lambda message transform is not"
                            " supported in API mode. The server does not execute"
                            " LambdaOp code, and an API request body cannot carry a"
                            " graph_template function step. Make the LambdaOp a"
                            " workflow output (it runs as an isolated FlowMesh python"
                            " task) or use a non-API LLMChatOp."
                        )
                    fn_args = [
                        [
                            (
                                Message(role=message[0].value, content=message[1])
                                if isinstance(message, tuple)
                                else Message(content=message)
                            )
                            for message in message_labels[inp_op.id]
                        ]
                        for inp_op in op.inputs
                    ]
                    fn_args_serialized = [
                        fn_arg if len(fn_arg) > 1 else fn_arg[0].content
                        for fn_arg in fn_args
                    ]
                    code = lambda_runtime.callable_source(op.fn, op.spec.code)
                    if not code:
                        raise ValueError(
                            f"LambdaOp '{op.id}': the source of its function cannot be"
                            " read, so it cannot be inlined into the LLM that consumes"
                            " it. Define it with a top-level def and pass its code, or"
                            " make it a workflow output so it runs as its own python"
                            " task"
                        )
                    # Inlined steps run in the FlowMesh worker's safe_eval namespace,
                    # which is stricter than a standalone python task. A lambda
                    # expression has no declared name, so it labels itself only.
                    fn_name: str | None = op.fn.__name__
                    if fn_name == lambda_runtime.LAMBDA_NAME:
                        fn_name = None
                    try:
                        lambda_runtime.validate_inline_source(code, fn_name)
                    except ValueError as exc:
                        raise ValueError(f"Invalid LambdaOp '{op.id}': {exc}") from exc
                    label = f"lambda_{op.id}"
                    steps[label] = (
                        lambda_runtime.inline_lambda_source(code, op.fn.__name__),
                        fn_args_serialized,
                        True,
                    )
                    ancestor_buffer[op.id] = [(Roles.USER, label)]

            elif isinstance(op, ParseOp):
                raise ValueError(
                    f"LLMOp '{llm_op_id}' consumes ParseOp '{op.id}' through its"
                    " message chain; a parsed record must be read through a router's"
                    " rule or default branch, so a failed record never reaches the"
                    " model."
                )
            elif has_lowering(op):
                output = self._op_output(op)
                if output.kind is OutputKind.JOIN:
                    raise ValueError(
                        f"LLMOp '{llm_op_id}' consumes the join '{op.id}' through its"
                        " message chain; read it through a node column"
                        " (rowwise_columns / aggregate_table) instead."
                    )
                if op.id not in columns:
                    columns[op.id] = Column(node=op.id, path=output.path)
                if output.row_count is not None and output.row_count > 1:
                    ancestor_row_counts[op.id] = output.row_count
                ancestor_buffer[op.id] = [(Roles.USER, op.id)]

            else:
                raise ValueError(
                    f"LLMOp '{llm_op_id}' cannot read message-chain op '{op.id}'"
                    f" ({type(op).__name__}); read it through a node column"
                    " (rowwise_columns / aggregate_table) instead."
                )

            return ancestor_buffer[op.id]

        message_order = _trace_ancestors(target_llm_op.inputs[0])
        if len(set(ancestor_row_counts.values())) > 1:
            raise ValueError(
                f"LLMOp '{llm_op_id}' binds message columns of different row"
                f" counts ({ancestor_row_counts}); every multi-row column must"
                " carry the same number of rows."
            )

        columns_spec = [
            (
                column.model_copy(update={"label": label})
                if column.label is None
                else column
            )
            for label, column in columns.items()
        ]
        format_steps = [
            FormatStep(
                label=label,
                arguments=list(kwargs),
                **({("function" if is_function else "template"): step_spec_string}),
            )
            for label, (step_spec_string, kwargs, is_function) in steps.items()
        ]
        format_messages = [
            (
                Message(role=message[0].value, content=message[1])
                if isinstance(message, tuple)
                else Message(content=message)
            )
            for message in message_order
        ]

        step_config = GraphTemplate(
            name="format",
            columns=columns_spec,
            options=TemplateOptions(
                format=FormatConfig(steps=format_steps, messages=format_messages)
            ),
        )

        return list(upstream_llm_ids), step_config
