from lumilake_server import paths
from lumilake_server.data_specs import (
    PYTHON_TASK_TYPE,
    Column,
    ColumnPlanEntry,
    DataType,
    FormatConfig,
    GraphTemplate,
    GraphTemplateData,
    ListData,
    LiteralColumn,
    Message,
    NodeRead,
    PlanKind,
    PythonData,
    PythonMode,
    TemplateOptions,
)
from lumilake_server.ops import DataOp, DataRetrievalOp, InputOp, LambdaOp, Op
from lumilake_server.ops.llm_ops import ImageGenerationOp, LLMVisionOp
from lumilake_server.runtime import python_step
from lumilake_server.runtime.runtime_graph.base import (
    _default_output_destination,
)
from lumilake_server.runtime.runtime_graph.lowering import (
    LoweringContext,
    LoweringResult,
    Phase,
    register,
)
from lumilake_server.runtime.runtime_graph.retrieval import _RetrievalBuilder
from lumilake_server.runtime.runtime_ops import RuntimeOp


class _VisionBuilder(_RetrievalBuilder):
    @staticmethod
    def _flattened_vision_ids(graph_dict: dict[str, Op]) -> set[str]:
        """The per-row VLMs over a retrieval, flattened to one embedding, one
        inference and a regroup step; readers bind to the regrouped output."""
        return {
            op_id
            for op_id, op in graph_dict.items()
            if isinstance(op, LLMVisionOp)
            and op.spec.rowwise_template
            and isinstance(graph_dict.get(op.spec.image_source), DataRetrievalOp)
        }

    @register(LLMVisionOp, Phase.LLM)
    def _lower_vision(
        self, op: LLMVisionOp, ctx: LoweringContext
    ) -> LoweringResult | None:
        """Lower a VLM to its embedding node and inference node, or to the four
        nodes a flattened per-row VLM runs as."""
        ctx.visited.add(op.id)
        ctx.visited.add(op.spec.image_source)
        self._mark_literal_column_producers_visited(
            op.spec.rowwise_columns, ctx.visited
        )
        runtime_ops = self._build_vlm_nodes_from_image_op(
            op.id,
            op,
            ctx.graph_dict,
            ctx.inputs_dict,
            ctx.visited,
            dsl_to_runtime=ctx.dsl_to_runtime,
            runtime_nodes=ctx.nodes,
        )
        return LoweringResult(nodes=runtime_ops)

    def _build_vlm_nodes_from_image_op(
        self,
        llm_op_id: str,
        llm_op: LLMVisionOp,
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
        visited_node_ids: set[str],
        dsl_to_runtime: dict[str, list[str]] | None = None,
        runtime_nodes: dict[str, RuntimeOp] | None = None,
    ) -> list[RuntimeOp]:
        if llm_op.spec.rowwise_template:
            upstream_llm_ids, _ = self._infer_structural_messages(
                llm_op_id,
                graph_dict,
                inputs_dict,
                visited_node_ids,
                dsl_to_runtime=dsl_to_runtime,
                runtime_nodes=runtime_nodes,
            )
            columns: list[Column] = []
            for column in llm_op.spec.rowwise_columns or []:
                if isinstance(column, LiteralColumn):
                    columns.append(Column(label=column.label, data=column.data))
                    continue
                upstream = graph_dict.get(column.node)
                if column.path is None and not isinstance(upstream, (InputOp, DataOp)):
                    raise ValueError(
                        f"Column '{column.label}' of consumer '{llm_op_id}' references"
                        f" node '{column.node}' without a path; only InputOp and DataOp"
                        " refs may omit it."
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
            if not columns:
                raise ValueError(f"LLMVisionOp {llm_op_id} has empty rowwise_columns")

            template_spec = GraphTemplate(
                name="format",
                columns=columns,
                options=TemplateOptions(
                    format=FormatConfig(
                        messages=[
                            Message(role="system", content=system_msg)
                            for system_msg in llm_op.spec.system_messages or []
                        ]
                        + [Message(role="user", content=llm_op.spec.rowwise_template)]
                    )
                ),
            )
        else:
            upstream_llm_ids, template_spec = self._infer_structural_messages(
                llm_op_id,
                graph_dict,
                inputs_dict,
                visited_node_ids,
                dsl_to_runtime=dsl_to_runtime,
                runtime_nodes=runtime_nodes,
            )

        image_source_id = llm_op.spec.image_source
        visited_node_ids.add(image_source_id)
        (
            embedding_data_spec,
            batch_column,
            source_dependencies,
        ) = self._resolve_vlm_image_source(
            llm_op=llm_op,
            graph_dict=graph_dict,
            inputs_dict=inputs_dict,
        )

        embedding_node_id = f"{llm_op_id}_embedding"
        model_spec = self._build_model_spec(
            llm_op.spec.config, "transformers", revision=llm_op.spec.revision
        )
        embedding_node = self._create_runtime_op(
            name=embedding_node_id,
            task_type="embedding",
            data_spec=embedding_data_spec,
            model_spec=model_spec,
            inference_spec={},
            backend="transformers",
            model=llm_op.spec.config.model,
            dependencies=source_dependencies,
            output_spec={
                "destination": _default_output_destination(),
                "artifacts": ["results.json", "visual_embeddings.pt"],
            },
        )

        inference_spec = llm_op.spec.config.inference_spec()
        backend_config = self._build_default_vllm_backend_config(enable_mm_embeds=True)

        if llm_op_id not in self._flattened_vlm_ids:
            template_spec.columns = [*template_spec.columns, batch_column]
            template_dependencies = self._collect_graph_template_dependencies(
                template_spec
            )
            dependencies = list(upstream_llm_ids) if upstream_llm_ids else []
            dependencies.extend(template_dependencies)
            dependencies.append(embedding_node_id)
            deduped_deps = []
            seen = set()
            for dep in dependencies:
                if dep in seen:
                    continue
                seen.add(dep)
                deduped_deps.append(dep)

            vlm_node = self._create_runtime_op(
                name=llm_op_id,
                task_type="inference",
                data_spec=GraphTemplateData(
                    type=DataType.GRAPH_TEMPLATE,
                    template=template_spec,
                    image_embedding=NodeRead(
                        node=embedding_node_id, path="embedding_file"
                    ),
                ),
                model_spec=self._build_model_spec(
                    llm_op.spec.config,
                    "vllm",
                    backend_config,
                    revision=llm_op.spec.revision,
                ),
                inference_spec=inference_spec,
                backend="vllm",
                model=llm_op.spec.config.model,
                dependencies=deduped_deps,
                source_op=llm_op,
            )
            return [embedding_node, vlm_node]

        # Flattened per-row VLM: one embedding + one inference over the flat
        # prompts, plus a flatten python step (renders one prompt per image)
        # and a regroup python step (back to one item per symbol). The image
        # source is the group boundary: it defines the per-symbol image counts,
        # and every other grouped column must match them.
        image_node = embedding_data_spec.node
        image_path = embedding_data_spec.path
        assert image_node is not None and image_path is not None
        image_dotted = paths.DotPath(image_path)
        if not image_dotted.is_relative_to(paths.ITEMS):
            raise ValueError(
                f"Per-row VLM '{llm_op_id}' image path '{image_path}' must start with "
                f"'{paths.ITEMS}.'"
            )
        image_entry = ColumnPlanEntry(
            kind=PlanKind.STAGE,
            node=image_node,
            path=str(image_dotted.relative_to(paths.ITEMS)),
            label=batch_column.label,
            grouped=True,
        )
        plan: list[ColumnPlanEntry] = [image_entry]
        flatten_deps = [image_node]
        for c in columns:
            if isinstance(c.data, ListData):
                if not isinstance(c.data.items, list):
                    raise ValueError(
                        f"Per-row VLM '{llm_op_id}' column '{c.label}' carries no"
                        " literal values"
                    )
                plan.append(
                    ColumnPlanEntry(
                        kind=PlanKind.LITERAL,
                        values=c.data.items,
                        label=c.label,
                        grouped=False,
                    )
                )
                continue
            if c.node is None:
                raise ValueError(
                    f"Per-row VLM '{llm_op_id}' column '{c.label}' reads no node"
                )
            up = graph_dict.get(c.node)
            if up is None:
                raise ValueError(
                    f"Per-row VLM '{llm_op_id}' column '{c.label}' reads node"
                    f" '{c.node}', which is not reachable in the graph."
                )
            if isinstance(up, LambdaOp) and up.takes_whole_columns:
                raise ValueError(
                    f"Column '{c.label}' of consumer '{llm_op_id}' references"
                    f" list-mode Lambda '{c.node}'; a flattened per-row VLM"
                    " cannot read a whole-column Lambda."
                )
            column_path = None if c.path is None else paths.DotPath(c.path)
            if (
                column_path is None
                or not column_path.is_relative_to(paths.ITEMS)
                or column_path == paths.ITEMS
            ):
                raise ValueError(
                    f"Column '{c.label}' of consumer '{llm_op_id}' reads the value "
                    f"'{c.path}' from '{c.node}', and a flattened per-row VLM reads "
                    f"only '{paths.ITEMS}.*' paths."
                )
            plan.append(
                ColumnPlanEntry(
                    kind=PlanKind.STAGE,
                    node=c.node,
                    path=str(column_path.relative_to(paths.ITEMS)),
                    label=c.label,
                    grouped=isinstance(up, DataRetrievalOp),
                )
            )
            flatten_deps.append(c.node)

        flatten_id = f"{llm_op_id}_flatten"
        flatten = self._create_runtime_op(
            name=flatten_id,
            task_type=PYTHON_TASK_TYPE,
            data_spec=PythonData(
                mode=PythonMode.FLATTEN,
                plan=plan,
                template=llm_op.spec.rowwise_template,
                timeout_s=python_step.DEFAULT_TIMEOUT_SECONDS,
            ),
            model_spec={},
            inference_spec={},
            backend=python_step.BACKEND,
            model="",
            dependencies=list(dict.fromkeys(flatten_deps)),
        )

        infer_id = f"{llm_op_id}_infer"
        infer_messages = [
            *template_spec.options.format.messages,
            Message(role="user", content="{prompt}"),
        ]
        infer_template = GraphTemplate(
            name="format",
            columns=[
                Column(
                    label="prompt",
                    node=flatten_id,
                    path=paths.VALUE_WHOLE_OUTPUT.as_dotted(),
                ),
                Column(
                    label=batch_column.label,
                    node=flatten_id,
                    path=paths.VALUE_WHOLE_OUTPUT.as_dotted(),
                ),
            ],
            options=TemplateOptions(format=FormatConfig(messages=infer_messages)),
        )
        infer = self._create_runtime_op(
            name=infer_id,
            task_type="inference",
            data_spec=GraphTemplateData(
                type=DataType.GRAPH_TEMPLATE,
                template=infer_template,
                image_embedding=NodeRead(node=embedding_node_id, path="embedding_file"),
            ),
            model_spec=self._build_model_spec(
                llm_op.spec.config,
                "vllm",
                backend_config,
                revision=llm_op.spec.revision,
            ),
            inference_spec=inference_spec,
            backend="vllm",
            model=llm_op.spec.config.model,
            dependencies=[flatten_id, embedding_node_id],
            source_op=llm_op,
        )

        regroup_deps = list(dict.fromkeys([infer_id, flatten_id, image_node]))
        regroup = self._create_runtime_op(
            name=llm_op_id,
            task_type=PYTHON_TASK_TYPE,
            data_spec=PythonData(
                mode=PythonMode.REGROUP,
                plan=[
                    ColumnPlanEntry(
                        kind=PlanKind.STAGE, node=infer_id, label="outputs"
                    ),
                    ColumnPlanEntry(
                        kind=PlanKind.STAGE, node=flatten_id, path="row", label="rows"
                    ),
                    image_entry.model_copy(update={"label": "groups"}),
                ],
                timeout_s=python_step.DEFAULT_TIMEOUT_SECONDS,
            ),
            model_spec={},
            inference_spec={},
            backend=python_step.BACKEND,
            model="",
            dependencies=regroup_deps,
        )

        return [flatten, embedding_node, infer, regroup]

    def _resolve_vlm_image_source(
        self,
        llm_op: LLMVisionOp,
        graph_dict: dict[str, Op],
        inputs_dict: dict[str, list[str]],
    ) -> tuple[ListData, Column, list[str]]:
        image_source_id = llm_op.spec.image_source
        if image_source_id not in graph_dict:
            raise ValueError(
                f"LLMVisionOp {llm_op.id} references unknown image source"
                f" '{image_source_id}'."
            )
        image_source_op = graph_dict[image_source_id]
        if isinstance(image_source_op, InputOp):
            if image_source_op.spec.name not in inputs_dict:
                raise ValueError(
                    f"Missing inputs for image source '{image_source_op.spec.name}'."
                )
            image_items = inputs_dict[image_source_op.spec.name]
            if not isinstance(image_items, list):
                raise ValueError(
                    f"Image inputs for '{image_source_op.spec.name}' must be a list."
                )
            embedding_data_spec = ListData(items=image_items)
            batch_column = Column(
                label=f"{image_source_op.id}_batch",
                data=ListData(items=["" for _ in range(len(image_items))]),
            )
            return embedding_data_spec, batch_column, []

        if isinstance(image_source_op, ImageGenerationOp):
            resolved_path = (
                paths.ITEMS.image.as_dotted()
                if llm_op.spec.image_path == "images"
                else llm_op.spec.image_path
            )
            embedding_data_spec = ListData(node=image_source_id, path=resolved_path)
            batch_column = Column(
                label=f"{image_source_id}_batch",
                node=image_source_id,
                path=resolved_path,
            )
            return embedding_data_spec, batch_column, [image_source_id]

        if isinstance(image_source_op, DataRetrievalOp):
            image_path = (
                llm_op.spec.image_path
                if llm_op.spec.image_path != "images"
                else self._op_output(image_source_op).path
            )
            embedding_data_spec = ListData(node=image_source_id, path=image_path)
            batch_column = Column(
                label=f"{image_source_id}_batch",
                node=image_source_id,
                path=image_path,
            )
            return embedding_data_spec, batch_column, [image_source_id]

        raise ValueError(
            "LLMVisionOp "
            f"{llm_op.id} image source must be an InputOp, ImageGenerationOp, "
            "or DataRetrievalOp "
            f"(got {type(image_source_op).__name__})."
        )
