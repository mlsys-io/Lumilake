import pytest
from flowmesh.models.result import PythonResult, ResultEnvelope

from lumilake_server import data_specs as ds
from lumilake_server.runtime import lambda_task_helpers as helpers
from lumilake_server.runtime import python_step as ps


def _run(code, path, inputs):
    ns = {}
    exec(compile(code.replace(ps.TASK_RUNTIME_MOUNT, str(path)), "<t>", "exec"), ns)
    return ns["main"](inputs)


def _mount(tmp, value):
    (d := tmp / str(len(list(tmp.iterdir())))).mkdir()
    env = ResultEnvelope(task_id="t", result=PythonResult(exit_code=0, value=value))
    (d / "results.json").write_text(env.model_dump_json(indent=2))
    return str(d)


def _m(node, code, plan, mode=None):
    step = ds.PythonData(
        code=code,
        fn_name="f",
        mode=mode,
        timeout_s=600,
        timeout_omitted=True,
        plan=[ds.ColumnPlanEntry.model_validate(x) for x in plan],
    )
    return ds.PythonChainMember(node_id=node, step=step)


@pytest.mark.parametrize(
    "first, second, mode, path",
    [
        (
            "def f(x): return str(x[0])+'1'",
            "def f(x): return str(x[0]).upper()",
            None,
            None,
        ),
        (
            "def f(x): return [x[0], x[0]]",
            "def f(xs): return json.dumps(xs)",
            ds.PythonMode.LIST,
            "output.k",
        ),
    ],
)
def test_fused_chain_matches_members_run_alone(
    task_runtime_path, tmp_path, first, second, mode, path
):
    plan = {"kind": "stage", "node": "src", **({"path": path} if path else {})}
    inputs = {"src": _mount(tmp_path, {"items": [{"output": {"k": "v"}}]})}
    a = _m("first", first, [plan], mode)
    b = _m("tail", second, [{"kind": "stage", "node": "first"}], mode)
    one = _run(ps.step_code("first", a.step, a.step.plan), task_runtime_path, inputs)
    exp = _run(
        ps.step_code("tail", b.step, b.step.plan),
        task_runtime_path,
        {"first": _mount(tmp_path, one)},
    )
    chain = ds.PythonChain(members=[a, b], timeout_s=1200)
    assert (
        _run(
            ps.chain_source(chain, [m.step.plan for m in chain.members]),
            task_runtime_path,
            inputs,
        )
        == exp
    )


def test_stage_reads_and_codec(task_runtime_path, tmp_path):
    plan = {"kind": "stage", "node": "src", "whole": True}
    inputs = {"src": _mount(tmp_path, {"items": [{"output": {"x": 1}}]})}
    code = "def f(c):\n a, b = c\n a[0]['x'] = 2\n return [str(b[0]['x'])]"
    step = _m("step", code, [plan, plan], ds.PythonMode.LIST)
    chain = ds.PythonChain(members=[step], timeout_s=1200)
    assert _run(
        ps.chain_source(chain, [step.step.plan]), task_runtime_path, inputs
    ) == {"items": [{"output": "1"}]}
    marker = tmp_path / "ran"
    good = _m(
        "good",
        f"def f(x):\n open({str(marker)!r}, 'w').write('x')\n return []",
        [],
        ds.PythonMode.LIST,
    )
    bad = _m("bad", "def f(x): return object()", [], ds.PythonMode.LIST)
    chain = ds.PythonChain(members=[bad, good], timeout_s=1200)
    with pytest.raises(RuntimeError, match="chain member bad failed"):
        _run(
            ps.chain_source(chain, [m.step.plan for m in (bad, good)]),
            task_runtime_path,
            {},
        )
    assert not marker.exists()
    text = helpers.canonical_result_text(
        {"items": [{"output": {float("nan"): 1, "x": float("nan")}}]}
    )
    assert '"NaN"' in text and '"x": null' in text
    with pytest.raises(UnicodeEncodeError):
        helpers.canonical_result_text({"items": [{"output": {"x": "a\ud800b"}}]})
