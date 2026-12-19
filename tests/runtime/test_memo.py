"""Fingerprints, keys, encoding and admission."""

import re
from typing import Any

import pytest
from pydantic import ValidationError

from lumilake_server.parser.native import read_native_payload
from lumilake_server.runtime import memo, memo_types
from lumilake_server.runtime.memo_types import NodePathRead, ReuseIneligible
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from tests.support.data_specs import runtime_op
from tests.support.workflows import compile_yaml

RUNTIME_VERSION = "1.0"
IMAGE_DIGEST = "sha256:" + "a" * 64
COMMIT = "b" * 40
PROVEN = (NodePathRead("up", "value.items.value"),)
COLUMN = {"label": "t", "node": "up", "path": "value.items.value"}
CHAT = {"type": "dataframe", "columns": [COLUMN], "messages": []}
COMPLETION = {"type": "list", "node": "up", "path": "value.items.value"}
GRAPH_TEMPLATE = {
    "type": "graph_template",
    "template": {"name": "t", "options": {"format": {}}},
}
NESTED = dict(
    CHAT, columns=[{"label": "x", "data": {"type": "list", "items": [["x"]]}}]
)


def model_node(
    spec: Any,
    revision=COMMIT,
    identifier="m",
    inference=None,
    max_model_len=2048,
    dependencies=("up",),
):
    model_spec = {"source": {"identifier": identifier, "revision": revision}}
    model_spec["vllm"] = {"max_model_len": max_model_len}
    inference_spec = inference or {"temperature": 0.5}
    return runtime_op(
        "m",
        "inference",
        "vllm",
        "m",
        spec,
        model_spec,
        inference_spec,
        dependencies=dependencies,
    )


def python_node(data: Any = None):
    return runtime_op("p", "python", "python", "", data or {"fn_name": "f"}, {}, {})


def test_admission_and_fingerprints() -> None:
    unavailable = ReuseIneligible.UNAVAILABLE_VERSION
    keyed_seed = ReuseIneligible.KEYED_SEED
    unsupported_input = ReuseIneligible.UNSUPPORTED_INPUT
    retrieval_node = runtime_op("r", "data_retrieval", "lumid", "m", {}, {}, {})
    api_node = runtime_op("r", "api", "api", "m", {}, {}, {})
    rows = [
        (python_node(), None, IMAGE_DIGEST, PROVEN, unavailable),
        (python_node(), "dev", IMAGE_DIGEST, PROVEN, unavailable),
        (model_node(CHAT), "dev", IMAGE_DIGEST, PROVEN, unavailable),
        (
            python_node({"fn_name": "seed_for_row"}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            keyed_seed,
        ),
        (
            retrieval_node,
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            ReuseIneligible.RETRIEVAL,
        ),
        (api_node, RUNTIME_VERSION, IMAGE_DIGEST, PROVEN, ReuseIneligible.API),
        (
            model_node(CHAT, inference={"seed": 1}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            None,
        ),
        (model_node(CHAT), "unknown", IMAGE_DIGEST, PROVEN, unavailable),
        (model_node(CHAT), RUNTIME_VERSION, "sha256:bad", PROVEN, unavailable),
        (
            model_node(CHAT, revision="main"),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            ReuseIneligible.UNPINNED,
        ),
        (
            model_node(GRAPH_TEMPLATE),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            ReuseIneligible.AGGREGATE,
        ),
        (
            model_node(CHAT, inference={"temperature": 0}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            None,
        ),
        (
            model_node(CHAT, inference={"num_beams": 2}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            None,
        ),
        (
            model_node(CHAT | {"seeds": [1, None]}, inference={"seed": 1}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            None,
        ),
        (
            model_node(CHAT | {"seeds": [1, 0]}, inference={"seed": 1}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            None,
        ),
        (
            model_node(NESTED, inference={"seed": 1}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            unsupported_input,
        ),
        (
            model_node(CHAT, inference={"seed": 1}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            (),
            unsupported_input,
        ),
        (
            model_node(COMPLETION, inference={"seed": 1}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            PROVEN,
            None,
        ),
        (
            model_node(COMPLETION, inference={"seed": 1}),
            RUNTIME_VERSION,
            IMAGE_DIGEST,
            (),
            unsupported_input,
        ),
    ]
    for node, version, image, proven, expected in rows:
        assert memo.eligibility(node, version, image, proven) is expected
    assert memo.fingerprint(python_node(), "dev", IMAGE_DIGEST) is unavailable
    assert memo.fingerprint(model_node(CHAT), "dev", IMAGE_DIGEST) is unavailable
    receipt = memo_types.UnitReceipt(
        key="x", disposition=memo_types.ReuseDisposition.SERVED
    )
    assert receipt.disposition is memo_types.ReuseDisposition.SERVED
    with pytest.raises(ValidationError):
        memo_types.UnitReceipt.model_validate({"key": "x", "disposition": "banana"})
    python_identity = memo_types.MemoFingerprint(
        kind=memo_types.MemoKind.PYTHON,
        runtime_version=RUNTIME_VERSION,
        image_digest=IMAGE_DIGEST,
        semantic="s",
    )
    assert memo.encode({"b": 1, "a": None}) == '{"b":1,"a":null}'
    assert memo.encode({"a": 1, "b": 2}) != memo.encode({"b": 2, "a": 1})
    assert re.fullmatch(memo_types.IMAGE_DIGEST, IMAGE_DIGEST)
    with pytest.raises(ValueError):
        memo.encode({"x": float("nan")})
    with pytest.raises(ValidationError):
        memo_types.MemoFingerprint.model_validate(
            python_identity.model_dump() | {"image_digest": "x"}
        )
    seeded = {"temperature": 0.5, "seed": 1}
    first = memo.fingerprint(
        model_node(CHAT, inference=seeded), RUNTIME_VERSION, IMAGE_DIGEST, PROVEN
    )
    renamed_upstream = model_node(
        CHAT | {"columns": [COLUMN | {"node": "up2"}]},
        inference=seeded,
        dependencies=("up2",),
    )
    renamed_proven = (NodePathRead("up2", "value.items.value"),)
    assert first == memo.fingerprint(
        renamed_upstream, RUNTIME_VERSION, IMAGE_DIGEST, renamed_proven
    )
    messages = [{"role": "user", "content": "y"}]
    variants = [
        model_node(CHAT, revision="c" * 40, inference=seeded),
        model_node(CHAT, identifier="o", inference=seeded),
        model_node(CHAT, max_model_len=8192, inference=seeded),
        model_node(CHAT, inference={"temperature": 0.7, "seed": 1}),
        model_node(CHAT, inference={"temperature": 0.5, "seed": 1, "n": 2}),
        model_node(CHAT | {"messages": messages}, inference=seeded),
        model_node(COMPLETION, inference={"temperature": 0.5, "seed": 1}),
    ]
    variant_fingerprints = [
        memo.fingerprint(variant, RUNTIME_VERSION, IMAGE_DIGEST, PROVEN)
        for variant in variants
    ]
    assert all(
        isinstance(fingerprint, memo_types.MemoFingerprint)
        for fingerprint in variant_fingerprints
    )
    assert all(fingerprint != first for fingerprint in variant_fingerprints)
    moved = model_node(CHAT | {"columns": [COLUMN | {"path": "x"}]}, inference=seeded)
    moved_fingerprint = memo.fingerprint(
        moved, RUNTIME_VERSION, IMAGE_DIGEST, (NodePathRead("up", "x"),)
    )
    assert isinstance(moved_fingerprint, memo_types.MemoFingerprint)
    assert moved_fingerprint != first
    aggregate = memo.fingerprint(
        model_node(GRAPH_TEMPLATE, inference=seeded),
        RUNTIME_VERSION,
        IMAGE_DIGEST,
        PROVEN,
    )
    assert aggregate is ReuseIneligible.AGGREGATE
    python_data: dict[str, Any] = {"fn_name": "f", "code": "x", "mode": "row"}
    python_data |= {
        "parse": {"format": "json"},
        "plan": [{"kind": "stage", "node": "a", "path": "p"}],
    }
    python_fingerprint = memo.fingerprint(
        python_node(python_data), RUNTIME_VERSION, IMAGE_DIGEST
    )
    other_stage = dict(python_data, plan=[{"kind": "stage", "node": "b", "path": "p"}])
    assert (
        memo.fingerprint(python_node(other_stage), RUNTIME_VERSION, IMAGE_DIGEST)
        == python_fingerprint
    )
    changes: list[dict[str, Any]] = [
        {"mode": "list"},
        {"code": "y"},
        {"fn_name": "g"},
        {"parse": {"format": "regex", "pattern": "(?P<x>x)"}},
        {"plan": []},
    ]
    for change in changes:
        changed = memo.fingerprint(
            python_node(python_data | change), RUNTIME_VERSION, IMAGE_DIGEST
        )
        assert changed != python_fingerprint


def test_parsed_to_dispatched_matrix() -> None:
    def build_nodes(workflow: str, image=IMAGE_DIGEST):
        builder = RuntimeGraphBuilder(worker_image_digest=image)
        return builder.build(compile_yaml(workflow)).nodes

    config = "config: &c {model: m, temperature: 0}, revision: &r " + COMMIT
    workflow = "reuse: true\nops:\n- {id: D, op: DataOp, data: [a]}\n"
    workflow += (
        "- {id: L, op: LambdaOp, inputs: [D], fn_name: f, code: 'def f(a,s):pass',\n"
    )
    workflow += "   seed: {key: {node: D, path: items.output}}}\n"
    workflow += f"- {{id: G, op: LLMCompletionOp, prompt: D, {config}}}\n"
    workflow += "- {id: U, op: LLMCompletionOp, prompt: L, config: *c, revision: *r}\n"
    workflow += (
        "- {id: O, op: LambdaOp, inputs: [D], fn_name: g, code: 'def g(a): a',\n"
    )
    workflow += "   reuse: false}\n"
    nodes = build_nodes(workflow)
    decisions = {node.memo for node in nodes.values()}
    admitted = [
        decision
        for decision in decisions
        if isinstance(decision, memo_types.MemoFingerprint)
    ]
    assert len(admitted) == 2
    for tag in ("first", "second"):
        custom_image = "reuse: true\nops:\n- {id: D, op: DataOp, data: [a]}\n"
        custom_image += (
            "- {id: L, op: LambdaOp, inputs: [D], fn_name: f, code: 'def f(a): a',\n"
        )
        custom_image += f"   image: custom:{tag}}}\n"
        lambda_decisions = [
            node.memo
            for node in build_nodes(custom_image).values()
            if "lambda" in node.node_id
        ]
        assert lambda_decisions == [ReuseIneligible.UNAVAILABLE_VERSION]
    assert decisions >= {
        ReuseIneligible.DISABLED,
        ReuseIneligible.KEYED_SEED,
        ReuseIneligible.UNSUPPORTED_INPUT,
    }
    lookup = next(
        node
        for node in nodes.values()
        if isinstance(node.memo, memo_types.MemoFingerprint)
    )
    op_id = lookup.node_id.removesuffix("__memo")
    infer = nodes[op_id + "__infer"]
    assert infer.model_spec["source"]["revision"] == COMMIT
    assert "revision" not in infer.inference_spec
    assert (
        build_nodes(workflow, None)[op_id].memo is ReuseIneligible.UNAVAILABLE_VERSION
    )
    assert build_nodes(workflow.replace("true", "false"))[op_id].memo is (
        ReuseIneligible.DISABLED
    )
    assert build_nodes(workflow.replace("model: m", "model: q"))[op_id].memo != (
        lookup.memo
    )
    serialized = compile_yaml(workflow).graph.serialize()
    assert sum(entry.get("reuse") is False for entry in serialized.values()) == 1
    assert read_native_payload({"graph": serialized, "reuse": True}, "w").reuse
    assert not read_native_payload({"graph": serialized}, "w").reuse
    payload = {"reuse": {"_id": "reuse", "_op": "DataOp"}}
    assert list(read_native_payload(payload, "w").graph) == ["reuse"]
