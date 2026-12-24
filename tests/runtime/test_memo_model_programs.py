import json
from collections.abc import Callable
from typing import Any

import pytest


def literal(label: str, values: list[Any], **more: Any) -> dict[str, Any]:
    return {"kind": "literal", "label": label, "values": values, **more}


def test_rows(pipe: Callable[..., Any]) -> None:
    plan = [
        literal("q", ["a", "b", "a", "a"]),
        literal("seed", [0, 1, 0, 1], role="seed"),
    ]
    lookup, cold = pipe(plan, {})
    sent = [(item["output"]["q"], item["seed"]) for item in lookup["items"]]
    assert sent == [("a", 0), ("b", 1), ("a", 1)]
    outputs = [item["output"] for item in cold["items"]]
    keys = [receipt["key"] for receipt in cold["receipts"]]
    assert [item["index"] for item in cold["items"]] == [0, 1, 2, 3]
    assert outputs[0] == outputs[2]
    assert len(set(outputs)) == 3
    assert keys[0] == keys[2]
    assert len(set(keys)) == 3
    entries = {keys[0]: "X", keys[1]: None}
    lookup, warm = pipe(plan, entries)
    assert [item["output"] for item in warm["items"]] == ["X", None, "X", outputs[3]]
    dispositions = [receipt["disposition"] for receipt in warm["receipts"]]
    assert len(lookup["items"]) == 1
    assert dispositions == ["served"] * 3 + ["computed"]
    lookup, hot = pipe(plan, entries | {keys[3]: ""})
    assert lookup["items"] == []
    assert hot["items"][3] == {"index": 3, "output": ""}
    assert hot["receipts"] == [{"key": key, "disposition": "served"} for key in keys]


def test_exclusion_and_missing_reply(pipe: Callable[..., Any]) -> None:
    plan = [literal("q", ["a", "b", "c", "d"])]
    outputs = ["x", '{"_fail": 1}', None, ""]
    invalid_reply = [{"output": outputs, "validation_ok": [False, True, None, True]}]
    _, merged = pipe(plan, {}, lambda items: invalid_reply)
    assert [item["output"] for item in merged["items"]] == outputs
    dispositions = [
        receipt and receipt["disposition"] for receipt in merged["receipts"]
    ]
    assert dispositions == [None, None, "computed", "computed"]
    with pytest.raises(ValueError, match="3 replies for 4 inputs"):
        pipe(plan, {}, lambda items: [{"output": outputs[:3]}])


def test_clinical_replies_are_stored_but_credential_shapes_are_not(
    pipe: Callable[..., Any],
) -> None:
    plan = [literal("q", ["a", "b", "c", "d", "e", "f", "g", "h", "i"])]
    escaped_once = '{"authorization": "Basic dXNlcjpwYXNz"}'
    escaped_twice = json.dumps({"output": escaped_once})
    outputs = [
        "satisfying the requirement for consent and authorization.",
        "The bearer of any commitment to stay in their standing position.",
        "authorization at sigir-201416 pos 4",
        '{"authorization": "Bearer fake-token-123456"}',
        "Authorization: Basic dXNlcjpwYXNz",
        "lumid_data_token=test-token-value",
        "Bearer abc:defghijk",
        escaped_once,
        escaped_twice,
    ]

    def reply(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"output": outputs, "validation_ok": [True] * len(outputs)}]

    _, merged = pipe(plan, {}, reply)
    assert [item["output"] for item in merged["items"]] == outputs
    dispositions = [
        receipt and receipt["disposition"] for receipt in merged["receipts"]
    ]
    assert dispositions == ["computed"] * 3 + [None] * 6


def test_shapes(pipe: Callable[..., Any]) -> None:
    lookup, _ = pipe([literal("q", ["a", "b"]), literal("t", ["T"])], {})
    rows = [item["output"] for item in lookup["items"]]
    assert rows == [{"q": "a", "t": "T"}, {"q": "b", "t": "T"}]
    _, empty = pipe([literal("q", []), literal("t", ["T"])], {})
    assert empty == {"items": [], "receipts": []}
    for mismatched in (literal("t", [1, 2, 3]), literal("s", [1], role="seed")):
        with pytest.raises(ValueError, match="rows"):
            pipe([literal("q", ["a", "b"]), mismatched], {})
    for entries, sampled, expected in (
        ({}, True, [None, None]),
        (None, False, None),
    ):
        lookup, merged = pipe([literal("q", ["a", "a"])], entries, sampled=sampled)
        assert len(lookup["items"]) == 2
        assert merged.get("receipts") == expected


def test_whole(pipe: Callable[..., Any]) -> None:
    plan = [literal("p", ["p1", "p2"])]
    lookup, cold = pipe(plan, {}, whole=True, seed=7)
    (receipt,) = cold["receipts"]
    assert [item["output"] for item in lookup["items"]] == ["p1", "p2"]
    lookup, warm = pipe(plan, {receipt["key"]: cold["items"]}, whole=True, seed=7)
    assert lookup["items"] == []
    assert warm["items"] == cold["items"]
    assert warm["receipts"] == [receipt | {"disposition": "served"}]
    _, empty = pipe([literal("p", [])], {}, whole=True)
    assert empty["items"] == []
    with pytest.raises(ValueError, match="replies"):
        pipe(plan, {}, lambda items: items[:1], whole=True)
