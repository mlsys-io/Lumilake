from typing import Any

import pytest

from lumilake_server.data_specs import (
    DataSpecModel,
    DataType,
    FormatConfig,
    GraphTemplate,
    GraphTemplateData,
    Message,
    NodeRead,
    TemplateOptions,
)
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.optimizer.multimodal_cost import (
    MultimodalCostCoefficients,
    NodeCostType,
    classify_multimodal_node,
    compute_gpu_exec_cost,
)
from lumilake_server.runtime.optimizer.schedule.models import ScheduleNode
from lumilake_server.runtime.runtime_ops import RuntimeOp


def _op(
    node_id: str,
    task_type: str,
    model: str = "",
    data_spec: Any = None,
    inference_spec: dict[str, Any] | None = None,
) -> RuntimeOp:
    return RuntimeOp(
        node_id=node_id,
        task_type=task_type,
        backend="vllm",
        model=model,
        data_spec=DataSpecModel() if data_spec is None else data_spec,
        inference_spec=inference_spec or {},
    )


def _node(
    node_id: str,
    task_type: str,
    model: str = "",
    data_spec: Any = None,
    inference_spec: dict[str, Any] | None = None,
) -> ScheduleNode:
    return ScheduleNode(
        op=_op(node_id, task_type, model, data_spec, inference_spec), engine="vllm"
    )


def _template_data(image_embedding: NodeRead | None = None) -> GraphTemplateData:
    return GraphTemplateData(
        type=DataType.GRAPH_TEMPLATE,
        template=GraphTemplate(
            name="format",
            options=TemplateOptions(
                format=FormatConfig(messages=[Message(content="{ref0}")])
            ),
        ),
        image_embedding=image_embedding,
    )


def test_multimodal_node_type_classification() -> None:
    text_node = _op("t", "inference", "foo-7B")
    embed_node = _op("e", "embedding", "foo-7B")
    vlm_node = _op(
        "v",
        "inference",
        "foo-7B",
        data_spec=_template_data(
            image_embedding=NodeRead(node="img_embed", path="embedding_file")
        ),
    )
    diff_node = _op("d", "diffusion", "foo-7B")

    assert classify_multimodal_node(text_node) == NodeCostType.TEXT_INFERENCE
    assert classify_multimodal_node(embed_node) == NodeCostType.VISION_EMBEDDING
    assert classify_multimodal_node(vlm_node) == NodeCostType.VISION_INFERENCE
    assert classify_multimodal_node(diff_node) == NodeCostType.IMAGE_GENERATION


def test_multimodal_exec_cost_formulas() -> None:
    coeffs = MultimodalCostCoefficients()
    s = 8.0
    q = 4

    text = compute_gpu_exec_cost(
        node=_op("t", "inference", "foo-8B"),
        model_size_b=s,
        input_query_count=q,
        coeffs=coeffs,
    )
    embed = compute_gpu_exec_cost(
        node=_op("e", "embedding", "foo-8B"),
        model_size_b=s,
        input_query_count=q,
        coeffs=coeffs,
    )
    vlm = compute_gpu_exec_cost(
        node=_op(
            "v",
            "inference",
            "foo-8B",
            data_spec=_template_data(image_embedding=NodeRead(node="n1")),
        ),
        model_size_b=s,
        input_query_count=q,
        coeffs=coeffs,
    )
    diff = compute_gpu_exec_cost(
        node=_op(
            "d",
            "diffusion",
            "foo-8B",
            inference_spec={
                "num_inference_steps": 60,
                "height": 768,
                "width": 768,
            },
        ),
        model_size_b=s,
        input_query_count=q,
        coeffs=coeffs,
    )

    assert text == pytest.approx(0.25 * s + 0.15 * q)
    assert embed == pytest.approx(0.10 * s + 0.08 * q)
    assert vlm == pytest.approx(0.30 * s + 0.25 * q)
    assert diff == pytest.approx((0.20 * s + 0.05 * q) * (60.0 / 30.0))


def test_diffusion_cost_scales_with_resolution() -> None:
    coeffs = MultimodalCostCoefficients()
    base = compute_gpu_exec_cost(
        node=_op(
            "d1",
            "diffusion",
            "foo-8B",
            inference_spec={
                "num_inference_steps": 30,
                "height": 768,
                "width": 768,
            },
        ),
        model_size_b=8.0,
        input_query_count=1,
        coeffs=coeffs,
    )
    high_res = compute_gpu_exec_cost(
        node=_op(
            "d2",
            "diffusion",
            "foo-8B",
            inference_spec={
                "num_inference_steps": 30,
                "height": 1536,
                "width": 1536,
            },
        ),
        model_size_b=8.0,
        input_query_count=1,
        coeffs=coeffs,
    )
    assert high_res == pytest.approx(base * 4.0)


def test_model_init_cost_pins_switch_penalty() -> None:
    optimizer = HaloOptimizer()
    init_sec_per_b = optimizer._model_init_sec_per_b

    model_a = "google/gemma-3-27b-it"
    model_b = "llava-hf/llava-1.5-7b"
    size_a = 27.0
    size_b = 7.0

    def node(node_id: str, model: str) -> ScheduleNode:
        return _node(node_id, "inference", model)

    a1, a2, a3, a4 = (node(f"a{i}", model_a) for i in range(4))
    b1, b2 = node("b1", model_b), node("b2", model_b)

    seq_ab = [a1, a2, b1, b2, a3, a4]
    total_ab = 0.0
    last: str | None = None
    for n in seq_ab:
        total_ab += optimizer._model_init_cost(n, last)
        last = n.op.model
    expected_ab = init_sec_per_b * (size_a + size_b + size_a)

    seq_b_then_a = [a1, b1, a2, a3, a4, b2]
    total_b_then_a = 0.0
    last = None
    for n in seq_b_then_a:
        total_b_then_a += optimizer._model_init_cost(n, last)
        last = n.op.model
    expected_b_then_a = init_sec_per_b * (size_a + size_b + size_a + size_b)

    assert total_ab == pytest.approx(expected_ab)
    assert total_b_then_a == pytest.approx(expected_b_then_a)
    assert total_ab < total_b_then_a


def test_invalid_diffusion_config_raises() -> None:
    coeffs = MultimodalCostCoefficients()
    with pytest.raises(ValueError):
        compute_gpu_exec_cost(
            node=_op(
                "d",
                "diffusion",
                "foo-8B",
                inference_spec={"num_inference_steps": 0},
            ),
            model_size_b=8.0,
            input_query_count=1,
            coeffs=coeffs,
        )
