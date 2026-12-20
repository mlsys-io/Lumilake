"""Row Python program table: compile the plan's lambda steps into programs."""

from typing import Any

import pytest

from lumilake_server.data_specs import PythonMode
from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.row_python import RowPythonRefusal
from lumilake_server.runtime.row_python_programs import (
    code_digest,
    compile_row_python,
)
from lumilake_server.runtime.row_repeat_plan import plan_from_repeat

_FUNCTIONS = {
    "prompt": "def profile_prompt(inputs):\n    return inputs",
    "confirm": "def profile_confirm(inputs):\n    return inputs",
    "decide": "def profile_decide(inputs):\n    return inputs",
    "conv": "def conv(inputs):\n    return inputs",
}


def _document(body: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "name": "t",
        "inputs": {"Touched": [], "TopicStrings": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": body[-1]["id"],
                "body": body,
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }


def _plan(body: list[dict[str, Any]]):
    workflow = read_workflow(_document(body))
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    return plan_from_repeat(
        repeat,
        plan_id="llm_t_Updated_1",
        input_id="input_t_Touched_2",
        gather_id="gather_t_Updated_3",
        invariant_nodes={"TopicStrings": "input_TopicStrings_4"},
    )


_PROMPT = {
    "id": "ProfilePrompt",
    "op": "LambdaOp",
    "inputs": ["$in", "TopicStrings"],
    "mode": "list",
    "fn_name": "profile_prompt",
    "uses": ["prompt"],
}
_CONV = {
    "id": "Conv",
    "op": "LambdaOp",
    "inputs": ["ProfilePrompt", "TopicStrings"],
    "mode": "list",
    "fn_name": "conv",
    "uses": ["conv"],
}
_DECIDE = {
    "id": "ProfileStep",
    "op": "LambdaOp",
    "inputs": ["$in", "ProfilePrompt", "TopicStrings"],
    "mode": "list",
    "fn_name": "profile_decide",
    "uses": ["decide"],
}


def test_two_independent_lambdas_compile_to_two_singletons():
    independent = {
        "id": "ProfileStep",
        "op": "LambdaOp",
        "inputs": ["$in", "TopicStrings"],
        "mode": "list",
        "fn_name": "profile_decide",
        "uses": ["decide"],
    }
    plan = _plan([_PROMPT, independent])
    table = compile_row_python(plan)
    assert len(table.programs) == 2
    prompt = table.program_for(plan.steps[0].step_id)
    assert [m.authored_id for m in prompt.members] == ["ProfilePrompt"]
    assert [(slot.kind, slot.name) for slot in prompt.slots] == [
        ("port", "carry"),
        ("invariant", "TopicStrings"),
    ]
    assert prompt.members[0].kind is PythonMode.LIST
    assert prompt.members[0].code_sha256 == code_digest(plan.steps[0].op.code)
    assert prompt.members[0].timeout_s == 600.0


def test_a_chain_of_lambdas_is_one_program_with_one_entry_and_exit():
    plan = _plan(
        [
            _PROMPT,
            _CONV,
            {
                "id": "ProfileStep",
                "op": "LambdaOp",
                "inputs": ["Conv", "TopicStrings"],
                "mode": "list",
                "fn_name": "profile_decide",
                "uses": ["decide"],
            },
        ]
    )
    table = compile_row_python(plan)
    assert len(table.programs) == 1
    program = table.programs[0]
    assert program.entry_step_id == plan.steps[0].step_id
    assert program.exit_step_id == plan.steps[2].step_id
    assert [m.authored_id for m in program.members] == [
        "ProfilePrompt",
        "Conv",
        "ProfileStep",
    ]
    assert [(slot.kind, slot.name) for slot in program.slots] == [
        ("port", "carry"),
        ("invariant", "TopicStrings"),
    ]
    assert program.outputs == (plan.steps[2].step_id,)


def test_a_router_source_ends_a_chain():
    body = [
        _PROMPT,
        {
            "id": "Route",
            "op": "RouterOp",
            "inputs": ["ProfilePrompt"],
            "path": "label",
            "default_branch": "ok",
            "rules": [{"branch": "retry", "match": "equals", "value": "retry"}],
        },
        {
            "id": "ProfileConfirm",
            "op": "LambdaOp",
            "inputs": ["Route.retry", "TopicStrings"],
            "mode": "list",
            "fn_name": "profile_confirm",
            "uses": ["confirm"],
        },
        {
            "id": "ProfileStep",
            "op": "LambdaOp",
            "inputs": ["Route.ok", "ProfileConfirm", "TopicStrings"],
            "mode": "list",
            "fn_name": "profile_decide",
            "uses": ["decide"],
        },
    ]
    plan = _plan(body)
    table = compile_row_python(plan)
    prompt_id = plan.steps[0].step_id
    assert table.program_for(prompt_id).exit_step_id == prompt_id
    # The router's generated branch partitions are singletons too, and no chain
    # crosses the router: ProfileStep reads two private ports (Route.ok and
    # ProfileConfirm) so it starts its own program.
    assert len(table.programs) == 5
    authored = {p.members[0].authored_id for p in table.programs}
    assert authored == {
        "ProfilePrompt",
        "Route.ok",
        "Route.retry",
        "ProfileConfirm",
        "ProfileStep",
    }


def test_a_gpu_step_is_refused_naming_repeat_and_step():
    body = [
        {
            **dict(_PROMPT),
            "inputs": ["$in"],
        }
    ]
    plan = _plan(body)
    broken = plan.model_copy(
        update={
            "steps": (
                plan.steps[0].model_copy(
                    update={
                        "op": plan.steps[0].op.model_copy(update={"gpu": {"count": 1}})
                    }
                ),
            )
        }
    )
    with pytest.raises(
        RowPythonRefusal, match="row repeat 'Updated' step 'ProfilePrompt'"
    ):
        compile_row_python(broken)


def test_an_image_override_is_refused():
    plan = _plan([_PROMPT])
    broken = plan.model_copy(
        update={
            "steps": (
                plan.steps[0].model_copy(
                    update={
                        "op": plan.steps[0].op.model_copy(update={"image": "custom:1"})
                    }
                ),
            )
        }
    )
    with pytest.raises(RowPythonRefusal, match="image override"):
        compile_row_python(broken)


def test_a_row_mode_step_uses_row_kind():
    plan = _plan(
        [
            {
                "id": "ProfilePrompt",
                "op": "LambdaOp",
                "inputs": ["$in"],
                "mode": "row",
                "fn_name": "profile_prompt",
                "uses": ["prompt"],
            }
        ]
    )
    table = compile_row_python(plan)
    assert table.programs[0].members[0].kind is PythonMode.ROW


def test_a_plan_with_no_python_steps_has_an_empty_table():
    plan = _plan(
        [
            {
                "id": "ProfileChat",
                "op": "LLMChatOp",
                "inputs": ["$in"],
                "rowwise_template": "prompt",
                "rowwise_columns": [{"label": "p", "node": "$in"}],
                "messages": [{"role": "user", "content": "{p}"}],
                "config": {"model": "m"},
            }
        ]
    )
    table = compile_row_python(plan)
    assert table.programs == ()
    assert table.by_entry_step == {}


def test_a_row_mode_step_with_two_inputs_is_refused():
    plan = _plan(
        [
            {
                "id": "ProfilePrompt",
                "op": "LambdaOp",
                "inputs": ["$in", "TopicStrings"],
                "mode": "row",
                "fn_name": "profile_prompt",
                "uses": ["prompt"],
            }
        ]
    )
    with pytest.raises(
        RowPythonRefusal,
        match=(
            "row repeat 'Updated' step 'ProfilePrompt': a row-mode step takes"
            " exactly one input list, got 2"
        ),
    ):
        compile_row_python(plan)
