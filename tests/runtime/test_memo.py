"""Fingerprints, keys, encoding and memo eligibility."""

import hashlib

import pytest
from pydantic import ValidationError

from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import (
    ColumnPlanEntry,
    ParseFormat,
    ParseSpec,
    PlanKind,
    PythonData,
    PythonMode,
    build_column_table,
)
from lumilake_server.ops import (
    OpMessage,
    llm_chat,
    llm_completion,
)
from lumilake_server.runtime.memo import (
    MemoFingerprint,
    ReuseIneligible,
    encode,
    fingerprint_digest,
    is_commit_revision,
    semantic_digest,
    unit_key,
)
from lumilake_server.runtime.memo_eligibility import memo_eligibility
from lumilake_server.runtime.memo_model import model_fingerprint, model_input_reason
from lumilake_server.runtime.memo_python import python_fingerprint
from tests.support.data_specs import runtime_op

_IMAGE = "sha256:" + "a" * 64
_COMMIT = "b" * 40


def _fp(semantic: str = "s") -> MemoFingerprint:
    return MemoFingerprint(
        kind="python_step",
        runtime_version="1.0",
        image_digest=_IMAGE,
        semantic=semantic,
    )


def test_encode_preserves_insertion_order_and_rejects_nan() -> None:
    assert encode({"b": 1, "a": [2, None]}) == '{"b":1,"a":[2,null]}'
    assert encode({"a": 1, "b": 2}) != encode({"b": 2, "a": 1})
    with pytest.raises(ValueError):
        encode({"x": float("nan")})


def test_unit_key_hashes_fingerprint_and_ordered_arguments() -> None:
    first = _fp()
    second = _fp("other")
    key = unit_key(first, {"a": 1, "b": 2})
    assert (
        key
        == hashlib.sha256(
            (fingerprint_digest(first) + encode({"a": 1, "b": 2})).encode()
        ).hexdigest()
    )
    assert key != unit_key(first, {"b": 2, "a": 1})
    assert key != unit_key(second, {"a": 1, "b": 2})
    assert fingerprint_digest(first) == semantic_digest(first.model_dump(mode="json"))


def test_fingerprint_accepts_digest_forms_and_rejects_others() -> None:
    MemoFingerprint(
        kind="model_op",
        runtime_version="1",
        image_digest="@" + _IMAGE,
        semantic="x",
    )
    for bad in ("sha256:abc", "main", "sha512:" + "a" * 64):
        with pytest.raises(ValidationError):
            MemoFingerprint(
                kind="model_op", runtime_version="1", image_digest=bad, semantic="x"
            )


def test_is_commit_revision_requires_full_lowercase_commit() -> None:
    assert is_commit_revision(_COMMIT)
    assert not is_commit_revision("main")
    assert not is_commit_revision("v1.2.3")
    assert not is_commit_revision("B" * 40)
    assert not is_commit_revision("b" * 39)


@pytest.mark.parametrize(
    ("task_type", "data_spec", "model_spec", "inference_spec", "samples", "reason"),
    [
        ("python", {}, {}, {}, False, None),
        ("api", {}, {}, {}, False, ReuseIneligible.API),
        ("data_retrieval", {}, {}, {}, False, ReuseIneligible.RETRIEVAL),
        (
            "python",
            {"fn_name": "seed_for_row"},
            {},
            {},
            False,
            ReuseIneligible.KEYED_SEED,
        ),
        (
            "python",
            {"fn_name": "samples_for_row"},
            {},
            {},
            False,
            ReuseIneligible.KEYED_SEED,
        ),
        ("embedding", {}, {}, {}, False, ReuseIneligible.EMBEDDING),
        ("diffusion", {}, {}, {}, False, ReuseIneligible.UNSUPPORTED),
        (
            "inference",
            {
                "type": "graph_template",
                "template": {"name": "t", "options": {"format": {"messages": []}}},
            },
            {"source": {"revision": _COMMIT}},
            {},
            False,
            ReuseIneligible.AGGREGATE,
        ),
        (
            "inference",
            {"type": "list", "items": ["a"]},
            {"source": {"revision": _COMMIT}},
            {},
            True,
            ReuseIneligible.UNSEEDED,
        ),
        (
            "inference",
            {"type": "list", "items": ["a"]},
            {"source": {"revision": "main"}},
            {},
            True,
            ReuseIneligible.UNSEEDED,
        ),
        (
            "inference",
            {"type": "list", "items": ["a"]},
            {"source": {"revision": "main"}},
            {"seed": 7},
            True,
            ReuseIneligible.UNPINNED,
        ),
        (
            "inference",
            {"type": "list", "items": ["a"]},
            {"source": {"revision": _COMMIT}},
            {"seed": 7},
            True,
            None,
        ),
        (
            "inference",
            {"type": "dataframe", "seeds": [1, 0]},
            {"source": {"revision": _COMMIT}},
            {},
            True,
            None,
        ),
        (
            "inference",
            {"type": "dataframe", "seeds": [1, None]},
            {"source": {"revision": _COMMIT}},
            {},
            True,
            ReuseIneligible.UNSEEDED,
        ),
        (
            "inference",
            {"type": "dataframe"},
            {"source": {"revision": _COMMIT}},
            {},
            False,
            None,
        ),
    ],
)
def test_eligibility_matrix(
    task_type: str,
    data_spec: dict,
    model_spec: dict,
    inference_spec: dict,
    samples: bool,
    reason: ReuseIneligible | None,
) -> None:
    node = runtime_op(
        "n",
        task_type,
        "vllm",
        "m",
        data_spec,
        model_spec,
        inference_spec,
        samples=samples,
    )
    assert memo_eligibility(node, True) is reason
    assert memo_eligibility(node, False) is ReuseIneligible.DISABLED


def _chat(**kwargs):
    columns = kwargs.pop("rowwise_columns", None)
    if columns is not None:
        columns = build_column_table(columns, "rowwise_columns")
    return llm_chat(
        [OpMessage(role="user", content="x")],
        config=GenerationConfig(model="m"),
        rowwise_template="{text}",
        rowwise_columns=columns,
        **kwargs,
    )


def test_model_input_reason_accepts_flat_chat_and_completion() -> None:
    flat = _chat(
        rowwise_columns=[
            {"label": "text", "data": {"type": "list", "items": ["a", "b"]}}
        ]
    )
    assert model_input_reason(flat) is None
    assert (
        model_input_reason(llm_completion(["a"], config=GenerationConfig(model="m")))
        is None
    )


def test_model_input_reason_bypasses_grouped_nested_and_whole_inputs() -> None:
    grouped = _chat(
        rowwise_columns=[
            {
                "label": "text",
                "data": {"type": "list", "items": ["a"], "grouped": True},
            }
        ]
    )
    nested = _chat(
        rowwise_columns=[
            {
                "label": "text",
                "data": {"type": "dataframe", "columns": []},
            }
        ]
    )
    assert model_input_reason(grouped) is ReuseIneligible.UNSUPPORTED_INPUT
    assert model_input_reason(nested) is ReuseIneligible.UNSUPPORTED_INPUT
    history = _chat(
        rowwise_columns=[{"label": "text", "data": {"type": "list", "items": ["a"]}}],
        return_history=True,
    )
    assert model_input_reason(history) is ReuseIneligible.UNSUPPORTED_INPUT
    plain = llm_chat(
        [OpMessage(role="user", content="x")],
        config=GenerationConfig(model="m"),
    )
    assert model_input_reason(plain) is ReuseIneligible.UNSUPPORTED_INPUT


def test_python_fingerprint_tracks_semantics_not_values_or_node_ids() -> None:
    base = PythonData(
        fn_name="f",
        mode=PythonMode.ROW,
        plan=[
            ColumnPlanEntry(kind=PlanKind.STAGE, node="a", path="value.items"),
            ColumnPlanEntry(kind=PlanKind.LITERAL, values=["x"]),
        ],
        parse=ParseSpec(format=ParseFormat.JSON),
    )
    fp = python_fingerprint(base, "1.0", _IMAGE)
    changed_node = base.model_copy(
        update={"plan": [base.plan[0].model_copy(update={"node": "b"}), base.plan[1]]}
    )
    changed_value = base.model_copy(
        update={
            "plan": [
                base.plan[0],
                base.plan[1].model_copy(update={"values": ["y"]}),
            ]
        }
    )
    changed_mode = base.model_copy(update={"mode": PythonMode.LIST})
    changed_code = base.model_copy(update={"code": "def f(): pass"})
    assert python_fingerprint(changed_node, "1.0", _IMAGE) == fp
    assert python_fingerprint(changed_value, "1.0", _IMAGE) == fp
    assert python_fingerprint(changed_mode, "1.0", _IMAGE) != fp
    assert python_fingerprint(changed_code, "1.0", _IMAGE) != fp
    assert python_fingerprint(base, "2.0", _IMAGE) != fp


def _model_op(*, config: GenerationConfig | None = None, node: str = "up", **kwargs):
    return llm_chat(
        [OpMessage(role="user", content="x")],
        config=config or GenerationConfig(model="m"),
        rowwise_template="{text}",
        rowwise_columns=build_column_table(
            [{"label": "text", "node": node, "path": "value.items"}],
            "rowwise_columns",
        ),
        **kwargs,
    )


def test_model_fingerprint_tracks_semantics_not_seeds_or_node_ids() -> None:
    op = _model_op()
    fp = model_fingerprint(op, _COMMIT, "1.0", _IMAGE)
    assert model_fingerprint(_model_op(node="other"), _COMMIT, "1.0", _IMAGE) == fp
    seeded = _model_op(config=GenerationConfig(model="m", seed=7, temperature=0.5))
    unseeded = _model_op(config=GenerationConfig(model="m", seed=9, temperature=0.5))
    assert model_fingerprint(seeded, _COMMIT, "1.0", _IMAGE) == model_fingerprint(
        unseeded, _COMMIT, "1.0", _IMAGE
    )
    assert model_fingerprint(op, _COMMIT, "1.0", _IMAGE) != model_fingerprint(
        _model_op(config=GenerationConfig(model="m", temperature=0.5)),
        _COMMIT,
        "1.0",
        _IMAGE,
    )
    assert model_fingerprint(op, _COMMIT, "1.0", _IMAGE) != model_fingerprint(
        op, "c" * 40, "1.0", _IMAGE
    )
    assert model_fingerprint(op, _COMMIT, "1.0", _IMAGE) != model_fingerprint(
        _model_op(config=GenerationConfig(model="m", n=2)),
        _COMMIT,
        "1.0",
        _IMAGE,
    )
