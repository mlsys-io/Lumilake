"""Run a rendered chain program locally beside its members run alone."""

from pathlib import Path

import pytest
from flowmesh.models.result import PythonResult, ResultEnvelope

from lumilake_server import data_specs as ds
from lumilake_server.runtime import lambda_task_helpers as helpers
from lumilake_server.runtime import python_step


def _run(code, runtime_path, inputs):
    ns = {}
    code = code.replace(python_step.TASK_RUNTIME_MOUNT, str(runtime_path))
    exec(compile(code, "<task>", "exec"), ns)
    return ns["main"](inputs)


def _mount(tmp_path, value):
    d = tmp_path / f"m{len(list(tmp_path.iterdir()))}"
    d.mkdir()
    envelope = ResultEnvelope(
        task_id="t",
        result=PythonResult(exit_code=0, value=value, metrics={}),
    )
    (d / "results.json").write_text(envelope.model_dump_json(indent=2))
    return str(d)


def _member(node, code, plan, mode=None):
    step = ds.PythonData(
        code=code,
        fn_name="f",
        mode=mode,
        plan=[ds.ColumnPlanEntry.model_validate(x) for x in plan],
        timeout_s=600,
        timeout_omitted=True,
    )
    return ds.PythonChainMember(node_id=node, step=step)


@pytest.mark.parametrize(
    "first, second, mode, path",
    [
        (
            "def f(x):\n    return str(x[0]) + '1'\n",
            "def f(x):\n    return str(x[0]).upper()\n",
            None,
            None,
        ),
        (
            "def f(x):\n    return [x[0], x[0]]\n",
            "def f(xs):\n    return json.dumps(xs)\n",
            ds.PythonMode.LIST,
            "output.k",
        ),
    ],
)
def test_fused_chain_matches_members_run_alone(
    task_runtime_path: Path, tmp_path: Path, first, second, mode, path
):
    plan = {"kind": "stage", "node": "src", **({"path": path} if path else {})}
    inputs = {"src": _mount(tmp_path, {"items": [{"output": {"k": "v"}}]})}
    a = _member("first", first, [plan], mode)
    b = _member("tail", second, [{"kind": "stage", "node": "first"}], mode)
    one = _run(
        python_step.step_code("first", a.step, a.step.plan), task_runtime_path, inputs
    )
    mounted = {"first": _mount(tmp_path, one)}
    expected = _run(
        python_step.step_code("tail", b.step, b.step.plan), task_runtime_path, mounted
    )
    chain = ds.PythonChain(members=[a, b], timeout_s=1200)
    code = python_step.chain_source(chain, [m.step.plan for m in chain.members])
    assert _run(code, task_runtime_path, inputs) == expected


def test_chain_canonical_text_handles_non_finite_and_unserializable_values(
    task_runtime_path: Path, tmp_path: Path
):
    text = helpers.canonical_result_text(
        {"items": [{"output": {float("nan"): 1, "x": float("nan")}}]}
    )
    assert '"NaN"' in text and '"x": null' in text
    with pytest.raises(UnicodeEncodeError):
        helpers.canonical_result_text({"items": [{"output": {"x": "a\ud800b"}}]})
    marker = tmp_path / "tail_ran"
    good = _member(
        "good",
        "import pathlib\n"
        "def f(x):\n"
        f"    pathlib.Path({str(marker)!r}).write_text('x')\n"
        "    return []\n",
        [],
        ds.PythonMode.LIST,
    )
    bad = _member("bad", "def f(x):\n    return object()\n", [], ds.PythonMode.LIST)
    chain = ds.PythonChain(members=[bad, good], timeout_s=1200)
    code = python_step.chain_source(chain, [m.step.plan for m in (bad, good)])
    with pytest.raises(RuntimeError, match="chain member bad failed"):
        _run(code, task_runtime_path, {})
    assert not marker.exists()


def test_chain_stage_reads_decode_fresh_copies(task_runtime_path: Path, tmp_path):
    plan = {"kind": "stage", "node": "src", "whole": True}
    inputs = {"src": _mount(tmp_path, {"items": [{"output": {"x": 1}}]})}
    code = (
        "def f(cols):\n"
        "    a, b = cols\n"
        "    if a is b:\n"
        "        return ['shared']\n"
        "    a[0]['x'] = 2\n"
        "    return [str(b[0]['x'])]\n"
    )
    step = _member("step", code, [plan, plan], ds.PythonMode.LIST)
    chain = ds.PythonChain(members=[step], timeout_s=1200)
    source = python_step.chain_source(chain, [step.step.plan])
    assert _run(source, task_runtime_path, inputs) == {"items": [{"output": "1"}]}
