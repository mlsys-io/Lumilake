"""Row Python program table: compile the plan's lambda steps into programs."""

from typing import Any

import pytest

from lumilake_server.data_specs import KeySeed, PythonMode, SeedKey
from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.row_python import RowPythonRefusal
from lumilake_server.runtime.row_python_programs import (
    code_digest,
    compile_row_python,
)
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan, plan_from_repeat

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


def _seeded_document(body: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "name": "rows",
        "seed": 20261104,
        "inputs": {"Rows": [], "Topics": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": body[-1]["id"],
                "body": body,
            }
        ],
        "outputs": [{"name": "rows", "ref": "Create"}],
    }


def _seeded_plan(body: list[dict[str, Any]]):
    workflow = read_workflow(_seeded_document(body))
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    return plan_from_repeat(
        repeat,
        plan_id="llm_rows_Create_1",
        input_id="input_rows_2",
        gather_id="gather_rows_3",
        invariant_nodes={"Topics": "input_topics_4"},
        job_seed=20261104,
    )


def _seeded_lambda(step_id: str, inputs: list[str]) -> dict[str, Any]:
    return {
        "id": step_id,
        "op": "LambdaOp",
        "inputs": inputs,
        "mode": "row",
        "seed": {"key": {"node": inputs[0], "path": "items.output.node_id"}},
        "fn_name": "eligibility",
        "code": "def eligibility(row, seed):\n    return row[0]\n",
    }


def test_a_seeded_row_member_compiles_as_a_singleton_between_unseeded_members():
    body = [
        {
            "id": "Head",
            "op": "LambdaOp",
            "inputs": ["$in", "Topics"],
            "mode": "list",
            "fn_name": "profile_prompt",
            "uses": ["prompt"],
        },
        _seeded_lambda("Eligibility", ["Head"]),
        {
            "id": "Tail",
            "op": "LambdaOp",
            "inputs": ["Eligibility"],
            "mode": "list",
            "fn_name": "profile_decide",
            "uses": ["decide"],
        },
    ]
    plan = _seeded_plan(body)
    table = compile_row_python(plan)
    assert [p.members[0].authored_id for p in table.programs] == [
        "Head",
        "Eligibility",
        "Tail",
    ]
    assert all(len(p.members) == 1 for p in table.programs)
    by_name = {p.members[0].authored_id: p.members[0] for p in table.programs}
    assert by_name["Head"].seeded is False
    assert by_name["Eligibility"].seeded is True
    assert by_name["Eligibility"].kind is PythonMode.ROW
    assert by_name["Tail"].seeded is False


def test_a_seeded_row_unseeded_chain_is_unchanged():
    body = [
        {
            "id": "Head",
            "op": "LambdaOp",
            "inputs": ["$in", "Topics"],
            "mode": "list",
            "fn_name": "profile_prompt",
            "uses": ["prompt"],
        },
        {
            "id": "Tail",
            "op": "LambdaOp",
            "inputs": ["Head", "Topics"],
            "mode": "list",
            "fn_name": "profile_decide",
            "uses": ["decide"],
        },
    ]
    plan = _seeded_plan(body)
    table = compile_row_python(plan)
    assert len(table.programs) == 1
    assert [m.authored_id for m in table.programs[0].members] == ["Head", "Tail"]
    assert all(m.seeded is False for m in table.programs[0].members)


def test_a_seeded_row_member_with_one_argument_is_refused():
    body = [
        {
            "id": "Eligibility",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "row",
            "seed": {"key": {"node": "$in", "path": "items.output.node_id"}},
            "fn_name": "profile_prompt",
            "code": "def profile_prompt(row):\n    return row[0]\n",
        }
    ]
    plan = _seeded_plan(body)
    with pytest.raises(ValueError, match="exactly 2 parameter"):
        compile_row_python(plan)


def test_an_unseeded_row_member_with_two_arguments_is_refused():
    body = [
        {
            "id": "Eligibility",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "row",
            "fn_name": "eligibility",
            "code": "def eligibility(row, seed):\n    return row[0]\n",
        }
    ]
    plan = _seeded_plan(body)
    with pytest.raises(ValueError, match="exactly 1 parameter"):
        compile_row_python(plan)


def test_a_seeded_list_mode_step_is_refused_at_planning():
    body = [
        {
            "id": "Eligibility",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "list",
            "seed": {"key": {"node": "$in", "path": "items.output.node_id"}},
            "fn_name": "eligibility",
            "code": "def eligibility(row, seed):\n    return row\n",
        }
    ]
    with pytest.raises(ValueError, match="needs a row-mode LambdaOp"):
        _seeded_plan(body)


def test_a_seeded_malformed_key_path_is_refused_at_lowering():
    body = [
        {
            "id": "Eligibility",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "row",
            "seed": {"key": {"node": "$in", "path": "node_id"}},
            "fn_name": "eligibility",
            "code": "def eligibility(row, seed):\n    return row[0]\n",
        }
    ]
    with pytest.raises(ValueError, match="key path must start with 'items.'"):
        _seeded_plan(body)


def test_a_seeded_wrong_source_is_refused_at_planning():
    body = [
        {
            "id": "Eligibility",
            "op": "LambdaOp",
            "inputs": ["$in", "Topics"],
            "mode": "row",
            "seed": {"key": {"node": "$in", "path": "items.output.node_id"}},
            "fn_name": "eligibility",
            "code": "def eligibility(row, seed):\n    return row[0]\n",
        }
    ]
    with pytest.raises(ValueError, match="takes exactly one row input"):
        _seeded_plan(body)


def test_seeded_member_refuses_a_malformed_key_shape_on_restore():
    body = [_seeded_lambda("Decide", ["$in"])]
    plan = _seeded_plan(body)
    step = plan.steps[0]
    bad = step.op.model_copy(
        update={"seed": KeySeed(key=SeedKey(node="$in", path="items.output.other"))}
    )
    broken = plan.model_copy(update={"steps": (step.model_copy(update={"op": bad}),)})
    with pytest.raises(ValueError, match="must read the repeat key 'node_id'"):
        RowRepeatPlan.model_validate(broken.model_dump())


def test_a_seeded_plan_restore_without_job_seed_is_refused():
    body = [_seeded_lambda("Decide", ["$in"])]
    plan = _seeded_plan(body)
    payload = plan.model_dump()
    payload["job_seed"] = None
    with pytest.raises(ValueError, match="carries no job seed"):
        RowRepeatPlan.model_validate(payload)


def test_an_old_unseeded_plan_restore_without_job_seed_is_admitted():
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
    payload = plan.model_dump()
    payload.pop("job_seed")
    restored = RowRepeatPlan.model_validate(payload)
    assert restored.job_seed is None
