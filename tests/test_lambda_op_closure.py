import textwrap

from lumilake_server.ops import LambdaOp, LambdaSpec, _serialize_fn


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
    op = LambdaOp(
        [["x"]],
        _make_quote_fn(payload),
        spec=LambdaSpec(
            fn_name=(_make_quote_fn(payload)).__name__,
            code=_serialize_fn(_make_quote_fn(payload)),
        ),
    )
    assert "SoundOfTexture" in op.spec.code
    ns: dict = {}
    exec(textwrap.dedent(op.spec.code), ns)  # noqa: S102
    assert "fn" in ns


def test_closure_with_digit_heavy_repr_does_not_inject_backreference() -> None:
    payload = "\\1 looks like a backref"
    op = LambdaOp(
        [["x"]],
        _make_backref_fn(payload),
        spec=LambdaSpec(
            fn_name=(_make_backref_fn(payload)).__name__,
            code=_serialize_fn(_make_backref_fn(payload)),
        ),
    )
    assert repr(payload) in op.spec.code
