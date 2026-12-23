"""Control-flow matrix on main: every control form by every YAML op of the registry.

A cell builds one document with the op under test and one control form, then
runs the real parser, graph compile and runtime graph builder. A refused cell
must raise the message the expected-refusal table names; every other cell must
build.
"""

import json
import re
from collections.abc import Callable
from typing import Any

import pytest

from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.yaml_workflow import SUPPORTED_OPS
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from tests.support.workflows import compile_spec

pytestmark = pytest.mark.usefixtures("lumid_envs")

_ROWS = [
    json.dumps({"id": "a", "text": "hello"}),
    json.dumps({"id": "b", "text": "world"}),
]
_GATE = "def gate(rows):\n    return [json.loads(r) for r in rows[0]]\n"
_NOP = "def nop(rows):\n    return list(rows[0])\n"

Entry = Callable[[str, str], dict[str, Any]]


def _entry(op: str, source: str, entry_id: str = "Op") -> dict[str, Any]:
    """The YAML entry of one registry op reading ``source``."""
    base: dict[str, Any] = {"id": entry_id, "op": op, "inputs": [source]}
    match op:
        case "DataOp":
            return {"id": entry_id, "op": "DataOp", "data": ["a", "b"]}
        case "DataRetrievalOp":
            return {
                **base,
                "data_spec": {
                    "type": "lumid",
                    "mode": "sql",
                    "template": "SELECT id, text FROM t WHERE id = '{id}' ORDER BY id",
                    "params": [{"label": "id", "node": source, "path": "items.output"}],
                },
            }
        case "MessageOp":
            return {**base, "messages": [{"role": "user", "content": "hello"}]}
        case "LLMChatOp":
            return {
                **base,
                "messages": [{"role": "user", "content": "hello"}],
                "config": {"model": "m"},
            }
        case "LLMCompletionOp":
            return {**base, "prompt": source, "config": {"model": "m"}}
        case "LLMVisionOp":
            return {
                **base,
                "image_source": "Start",
                "messages": [{"role": "user", "content": "hello"}],
                "config": {"model": "m"},
            }
        case "ImageGenerationOp":
            return {**base, "content": source, "config": {"model": "m"}}
        case "EmbeddingOp":
            return {**base, "input": source, "config": {"model": "m"}}
        case "ClassificationOp":
            return {
                **base,
                "query": source,
                "candidates": source,
                "config": {"model": "m"},
            }
        case "HttpFetchOp":
            return {**base, "query": source, "url": "https://example.com/{query}"}
        case "FormatOp":
            return {**base, "template": "{ref0}", "format_kwargs": {"ref0": source}}
        case "LambdaOp":
            return {**base, "fn_name": "nop", "code": _NOP}
        case "ParseOp":
            return {**base, "format": "json"}
        case "JoinOp":
            return {**base, "by": "id"}
    raise AssertionError(op)


def _src(src_id: str = "Src", fn: str = "gate") -> dict[str, Any]:
    code = _GATE if fn == "gate" else _NOP
    return {
        "id": src_id,
        "op": "LambdaOp",
        "inputs": ["Start"],
        "mode": "list",
        "fn_name": fn,
        "code": code,
    }


def _row_src(src_id: str = "Src") -> dict[str, Any]:
    return {
        "id": src_id,
        "op": "LambdaOp",
        "inputs": ["Start"],
        "mode": "row",
        "fn_name": "row",
        "code": "def row(r):\n    return json.loads(r[0])\n",
    }


def _tail(op: str, ref: str) -> dict[str, Any]:
    """A consumer of every registry op's output, picked per op."""
    if op in ("ClassificationOp", "FormatOp", "MessageOp", "LLMVisionOp"):
        return {
            "id": "Out",
            "op": "LLMChatOp",
            "inputs": [ref],
            "config": {"model": "m"},
            "messages": [{"role": "user", "content": ref}],
        }
    return {
        "id": "Out",
        "op": "LambdaOp",
        "inputs": [ref],
        "mode": "row",
        "fn_name": "nop",
        "code": "def nop(row):\n    return row\n",
    }


def _rep(
    rep_id: str, source: str, output: str, body: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "id": rep_id,
        "op": "RepeatOp",
        "times": 2,
        "input": source,
        "output": output,
        "body": body,
    }


def _router(router_id: str, source: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": router_id,
        "op": "RouterOp",
        "inputs": [source],
        "path": "text",
        "default_branch": "ok",
        "rules": [{"branch": "fail", "match": "contains", "value": "x"}],
        **extra,
    }


def _join(join_id: str, inputs: list[str]) -> dict[str, Any]:
    return {"id": join_id, "op": "JoinOp", "inputs": inputs, "by": "id"}


_FORMS = [
    "plain",
    "times_repeat",
    "nested_times_repeat",
    "router",
    "router_over_router",
    "router_error_branch",
    "join",
    "condition",
    "repeat_of_router",
    "router_of_repeat",
    "repeat_of_join",
    "join_of_repeat",
    "join_of_router",
    "condition_on_repeat",
]


def _ops(form: str, op: str) -> list[dict[str, Any]]:
    """The ops of one control form around the registry op under test."""
    ops = _form_ops(form, op)
    if op == "FormatOp":
        for entry in ops:
            if entry.get("id") == "Src":
                entry.clear()
                entry.update(_row_src())
    return ops


def _form_ops(form: str, op: str) -> list[dict[str, Any]]:

    def make(source: str, entry_id: str = "Op") -> dict[str, Any]:
        return _entry(op, source, entry_id)

    if form == "plain":
        return [_src(), make("Src"), _tail(op, "Op")]
    if form == "times_repeat":
        return [_src(), _rep("R", "Src", "Op", [make("$in")]), _tail(op, "R")]
    if form == "nested_times_repeat":
        inner = _rep("Inner", "$in", "Op", [make("$in")])
        return [_src(), _rep("R", "Src", "Inner", [inner]), _tail(op, "R")]
    if form == "router":
        return [_src(), _router("Route", "Src"), make("Route.ok"), _tail(op, "Op")]
    if form == "router_over_router":
        return [
            _src(),
            _router("Route", "Src"),
            _router("Route2", "Route.ok"),
            make("Route2.ok"),
            _tail(op, "Op"),
        ]
    if form == "router_error_branch":
        return [
            _src(),
            _router("Route", "Src", error_branch=True),
            make("Route.error"),
            _tail(op, "Op"),
        ]
    if form == "join":
        return [
            _src(),
            _src("Src2"),
            _join("J", ["Src", "Src2"]),
            make("J"),
            _tail(op, "Op"),
        ]
    if form == "condition":
        entry = {
            **make("Src"),
            "condition": {"node": "Src", "field": "items.0.output", "equals": "x"},
        }
        return [_src(), entry, _tail(op, "Op")]
    if form == "repeat_of_router":
        return [
            _src(),
            _rep("R", "Src", "Op", [_router("Route", "$in"), make("Route.ok")]),
            _tail(op, "R"),
        ]
    if form == "router_of_repeat":
        return [
            _src(),
            _rep("R", "Src", "Op", [make("$in")]),
            _router("Route", "R"),
            make("Route.ok", "After"),
            _tail(op, "After"),
        ]
    if form == "repeat_of_join":
        return [
            _src(),
            _rep("R", "Src", "Op", [_join("J", ["$in", "$in"]), make("J")]),
            _tail(op, "R"),
        ]
    if form == "join_of_repeat":
        return [
            _src(),
            _rep("R", "Src", "Op", [make("$in")]),
            _join("J", ["R", "Src"]),
            make("J", "After"),
            _tail(op, "After"),
        ]
    if form == "join_of_router":
        return [
            _src(),
            _router("Route", "Src"),
            _join("J", ["Src", "Route.ok"]),
            make("J"),
            _tail(op, "Op"),
        ]
    if form == "condition_on_repeat":
        entry = {
            **make("$in"),
            "condition": {"node": "Src", "field": "items.0.output", "equals": "x"},
        }
        return [_src(), _rep("R", "Src", "Op", [entry]), _tail(op, "R")]
    raise AssertionError(form)


_EXPECTED_REFUSALS: dict[tuple[str, str], str] = {
    # Atoms with no task of their own cannot carry a condition.
    ("condition", "DataOp"): "runs no task of its own",
    ("condition", "MessageOp"): "runs no task of its own",
    ("condition", "FormatOp"): "runs no task of its own",
    ("condition_on_repeat", "DataOp"): "runs no task of its own",
    ("condition_on_repeat", "MessageOp"): "runs no task of its own",
    ("condition_on_repeat", "FormatOp"): "runs no task of its own",
    # A consumers message chain cannot read a list-mode Lambda, a join, or a
    # FormatOp's output, so FormatOp fails through its Out chat in these forms;
    # the router/join arms still read the list-mode source the op replaced.
    ("router", "FormatOp"): "consumes the list-mode LambdaOp",
    ("router_over_router", "FormatOp"): "consumes the list-mode LambdaOp",
    ("router_error_branch", "FormatOp"): "consumes the list-mode LambdaOp",
    ("join", "FormatOp"): "consumes the join",
    ("join_of_repeat", "FormatOp"): "consumes the join",
    ("join_of_router", "FormatOp"): "consumes the join",
    ("repeat_of_join", "FormatOp"): "compiled to no runtime node before the join",
    ("repeat_of_join", "MessageOp"): "compiled to no runtime node before the join",
    ("join_of_repeat", "MessageOp"): "compiled to no runtime node before the join",
    # A list-mode Lambda in the router arms refused a FormatOp or MessageOp input.
    ("repeat_of_router", "FormatOp"): "list-mode input must be an op the graph lowers",
    ("repeat_of_router", "MessageOp"): "list-mode input must be an op the graph lowers",
    ("router_of_repeat", "FormatOp"): "list-mode input must be an op the graph lowers",
    ("router_of_repeat", "MessageOp"): "list-mode input must be an op the graph lowers",
    # A FormatOp inside a repeat never lowers, so the builder leaves it unvisited.
    ("times_repeat", "FormatOp"): "were not visited during traversal",
    ("nested_times_repeat", "FormatOp"): "were not visited during traversal",
}


@pytest.mark.parametrize("op", sorted(SUPPORTED_OPS))
@pytest.mark.parametrize("form", _FORMS)
def test_control_form_by_op(form: str, op: str) -> None:
    ops = _ops(form, op)
    doc = {
        "name": "m",
        "inputs": {"Start": _ROWS},
        "ops": ops,
        "outputs": [{"name": "out", "ref": "Out"}],
    }
    expected = _EXPECTED_REFUSALS.get((form, op))
    if expected is not None:
        with pytest.raises(ValueError, match=re.escape(expected)):
            parsed = parse_yaml_payload(doc)["m"]
            RuntimeGraphBuilder().build(compile_spec(parsed))
        return
    parsed = parse_yaml_payload(doc)["m"]
    compiled = compile_spec(parsed)
    runtime = RuntimeGraphBuilder().build(compiled)
    if form.startswith("condition"):
        assert any(node.condition is not None for node in runtime.nodes.values())
    assert runtime.nodes
