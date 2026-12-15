"""Run a rendered chain program locally and compare it with its members run alone."""

import json
from pathlib import Path
from typing import Any

import pytest

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    PythonChain,
    PythonChainMember,
    PythonData,
    PythonMode,
)
from lumilake_server.runtime import lambda_task_helpers as helpers
from lumilake_server.runtime import python_step


def _stage(tmp_path: Path, name: str, value: dict[str, Any]) -> str:
    stage = tmp_path / name
    stage.mkdir()
    (stage / "results.json").write_text(
        json.dumps({"task_id": "t", "result": value}), encoding="utf-8"
    )
    return str(stage)


def _step(
    node: str,
    code: str,
    fn_name: str,
    plan: list[dict[str, Any]],
    *,
    mode: PythonMode = PythonMode.ROW,
) -> PythonData:
    return PythonData(
        code=code,
        fn_name=fn_name,
        plan=[ColumnPlanEntry.model_validate(entry) for entry in plan],
        mode=mode if mode is not PythonMode.ROW else None,
        timeout_s=600,
        timeout_omitted=True,
    )


def _run(
    member: PythonData, runtime_path: Path, inputs: dict[str, str]
) -> dict[str, Any]:
    code = python_step.step_code("n", member, member.plan).replace(
        python_step.TASK_RUNTIME_MOUNT, str(runtime_path)
    )
    namespace: dict[str, Any] = {}
    exec(compile(code, "<member>", "exec"), namespace)
    return namespace["main"](inputs)


def _chain_code(members: list[PythonChainMember], runtime_path: Path) -> str:
    chain = PythonChain(members=members, timeout_s=600 * len(members))
    plans = [member.step.plan for member in chain.members]
    return python_step.chain_source(chain, plans).replace(
        python_step.TASK_RUNTIME_MOUNT, str(runtime_path)
    )


def _run_chain(
    members: list[PythonChainMember], runtime_path: Path, inputs: dict[str, str]
) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(compile(_chain_code(members, runtime_path), "<chain>", "exec"), namespace)
    return namespace["main"](inputs)


def _mount_member(tmp_path: Path, member_result: dict[str, Any]) -> dict[str, str]:
    stage = tmp_path / "member"
    stage.mkdir()
    (stage / "results.json").write_text(
        json.dumps({"result": {"value": member_result}}), encoding="utf-8"
    )
    return {"first": str(stage)}


def test_fused_chain_gives_the_tail_result_of_members_run_alone(
    task_runtime_path: Path,
    tmp_path: Path,
) -> None:
    inputs = {
        "src": _stage(tmp_path, "src", {"items": [{"output": "a"}, {"output": "b"}]})
    }
    first = PythonChainMember(
        node_id="first",
        step=_step(
            "first",
            "def f(x):\n    return str(x[0]) + '1'\n",
            "f",
            [{"kind": "stage", "node": "src"}],
        ),
    )
    second = PythonChainMember(
        node_id="tail",
        step=_step(
            "tail",
            "def f(x):\n    return str(x[0]).upper()\n",
            "f",
            [{"kind": "stage", "node": "first"}],
        ),
    )
    one = _run(first.step, task_runtime_path, inputs)
    expected = _run(second.step, task_runtime_path, _mount_member(tmp_path, one))

    assert _run_chain([first, second], task_runtime_path, inputs) == expected


def test_fused_chain_matches_projected_and_tuple_cells(
    task_runtime_path: Path,
    tmp_path: Path,
) -> None:
    inputs = {"src": _stage(tmp_path, "src", {"items": [{"output": {"k": "v"}}]})}
    first = PythonChainMember(
        node_id="first",
        step=_step(
            "first",
            "def f(x):\n    return [x[0], x[0]]\n",
            "f",
            [{"kind": "stage", "node": "src", "path": "output.k"}],
            mode=PythonMode.LIST,
        ),
    )
    second = PythonChainMember(
        node_id="tail",
        step=_step(
            "tail",
            "def f(xs):\n    return json.dumps(xs)\n",
            "f",
            [{"kind": "stage", "node": "first"}],
            mode=PythonMode.LIST,
        ),
    )
    one = _run(first.step, task_runtime_path, inputs)
    expected = _run(second.step, task_runtime_path, _mount_member(tmp_path, one))

    assert _run_chain([first, second], task_runtime_path, inputs) == expected


def test_chain_canonical_text_turns_a_non_finite_value_into_null_and_names_failures(
    task_runtime_path: Path,
) -> None:
    assert '"x": null' in helpers.canonical_result_text(
        {"items": [{"output": {"x": float("nan")}}]}
    )
    good = PythonChainMember(
        node_id="good",
        step=_step(
            "good",
            "def f(x):\n    return [float('nan')]\n",
            "f",
            [],
            mode=PythonMode.LIST,
        ),
    )
    bad = PythonChainMember(
        node_id="bad",
        step=_step(
            "bad", "def f(x):\n    return object()\n", "f", [], mode=PythonMode.LIST
        ),
    )
    namespace: dict[str, Any] = {}
    exec(
        compile(_chain_code([good, bad], task_runtime_path), "<chain>", "exec"),
        namespace,
    )
    with pytest.raises(RuntimeError, match="chain member bad failed"):
        namespace["main"]({})
