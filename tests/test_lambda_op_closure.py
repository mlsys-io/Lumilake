from lumilake_server.ops import lambda_op
from lumilake_server.utils import lambda_runtime


def _make_quote_fn(payload: object):
    def fn(inputs: tuple[str, ...]) -> str:  # pragma: no cover - serialized
        return str(payload)

    return fn


def _make_backref_fn(payload: str):
    def fn(inputs: tuple[str, ...]) -> str:  # pragma: no cover - serialized
        return str(payload)

    return fn


def test_closure_with_mixed_quotes_does_not_break_repr_substitution() -> None:
    payload = {"k": '"SoundOfTexture\' on a Prayer" is a song title'}
    op = lambda_op([["x"]], _make_quote_fn(payload))
    assert "SoundOfTexture" in op.spec.code
    fn = lambda_runtime.materialize(op.spec.code)
    assert fn((payload,)) == str(payload)


def test_closure_with_digit_heavy_repr_does_not_inject_backreference() -> None:
    payload = "\\1 looks like a backref"
    op = lambda_op([["x"]], _make_backref_fn(payload))
    assert repr(payload) in op.spec.code
