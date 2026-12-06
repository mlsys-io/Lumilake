import re
from collections.abc import Callable, Sequence
from typing import Any, Self

import dill
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from lumilake_server.data_specs import (
    ExpandOnEmpty,
    GpuRequest,
    KeySeed,
    NodeRead,
    PythonMode,
    ReduceOnFail,
)
from lumilake_server.ops.data_ops import DataOp
from lumilake_server.ops.ops import Op, SingleDtype
from lumilake_server.ops.spec_validation import validate_fields
from lumilake_server.paths import DotPath
from lumilake_server.utils.lambda_runtime import validate_source

MAX_TIMEOUT_S = 600.0
# FlowMesh caps a python task's timeoutSeconds at 3600; a LambdaOp that runs in
# a custom container image may need longer than the default cap.
MAX_IMAGE_TIMEOUT_S = 3600.0
MIN_MEMORY_MB = 128
MAX_MEMORY_MB = 8192


LAMBDA_MODES = frozenset(
    {
        PythonMode.ROW,
        PythonMode.LIST,
        PythonMode.ALIGNED,
        PythonMode.EXPAND,
        PythonMode.REDUCE,
    }
)
_LAMBDA_MODE_WORDS = frozenset(mode.value for mode in LAMBDA_MODES)


RowLambdaFn = Callable[[tuple[SingleDtype, ...]], str]
ListLambdaFn = Callable[[tuple[list[Any], ...]], list[Any]]
ExpandLambdaFn = Callable[[tuple[Any, ...]], list[Any]]
ReduceLambdaFn = Callable[[list[tuple[Any, ...]]], Any]
# A seeded function takes each row's seed as its second argument, so only a mode that
# calls it once per row carries one.
SEED_MODES = frozenset({PythonMode.ROW, PythonMode.EXPAND})
CLEARS_KEY = "_clears_markers"
"""The private serialized key for ``LambdaOp.clears_markers``."""
UNDECODED_COLUMN_KEY = "_undecoded_columns"
"""The private serialized key for the inputs a fan-out reads undecoded."""
SEED_STEP_KEY = "_seed_step"
"""The private serialized key marking the row function a key form generates."""


class LambdaEntry(BaseModel):
    """The fields a user writes on a `LambdaOp` entry.

    ``extra="forbid"`` closes the entry: a user key this model does not name is
    a validation error rather than a silently dropped field, and the
    parser-owned ``clears_markers`` is not one of them.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    fn_name: StrictStr
    code: StrictStr = Field(alias="_code")
    mode: PythonMode = PythonMode.ROW
    by: StrictStr | None = None
    timeout_s: StrictFloat | None = Field(default=None, gt=0)
    memory_mb: StrictInt | None = Field(
        default=None, ge=MIN_MEMORY_MB, le=MAX_MEMORY_MB
    )
    image: StrictStr | None = None
    gpu: GpuRequest | None = None
    expected_runtime_s: StrictFloat | None = Field(default=None, gt=0)
    cache: StrictBool | None = None
    on_fail: ReduceOnFail | None = None
    on_empty: ExpandOnEmpty | None = None
    seed: KeySeed | NodeRead | None = None

    @field_validator("mode", mode="before")
    @classmethod
    def _lambda_mode(cls, value: object) -> object:
        """Refuse a word no Lambda mode names before the enum lists every
        python mode it holds."""
        if isinstance(value, str) and value not in _LAMBDA_MODE_WORDS:
            raise ValueError(f"must be one of {sorted(_LAMBDA_MODE_WORDS)}")
        return value

    @field_validator("image")
    @classmethod
    def _image_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @model_validator(mode="after")
    def _by_needs_reduce(self) -> Self:
        if self.mode is not PythonMode.REDUCE:
            if self.by is not None:
                raise ValueError(
                    f"'by' is only valid in reduce mode (got mode {self.mode.value!r})"
                )
            return self
        parts = list(DotPath(self.by).parts) if self.by is not None else []
        if not parts or any(
            not isinstance(part, str) or part != part.strip() for part in parts
        ):
            raise ValueError(
                "reduce mode requires 'by' to be a dotted path of non-empty segments"
                f" (got {self.by!r})"
            )
        return self

    @model_validator(mode="after")
    def _policy_needs_its_mode(self) -> Self:
        if self.on_fail is not None and self.mode is not PythonMode.REDUCE:
            raise ValueError(
                f"'on_fail' is only valid in reduce mode (got mode {self.mode.value!r})"
            )
        if self.on_empty is not None and self.mode is not PythonMode.EXPAND:
            raise ValueError(
                "'on_empty' is only valid in expand mode "
                f"(got mode {self.mode.value!r})"
            )
        return self

    @model_validator(mode="after")
    def _seed_needs_a_per_row_mode(self) -> Self:
        if self.seed is not None:
            check_seed_mode(self.mode)
        return self

    @model_validator(mode="after")
    def _runtime_within_timeout(self) -> Self:
        cap = MAX_IMAGE_TIMEOUT_S if self.image else MAX_TIMEOUT_S
        if self.timeout_s is not None and self.timeout_s > cap:
            raise ValueError(f"timeout_s must be in (0, {cap:g}], got {self.timeout_s}")
        effective_timeout = (
            self.timeout_s if self.timeout_s is not None else MAX_TIMEOUT_S
        )
        if (
            self.expected_runtime_s is not None
            and self.expected_runtime_s > effective_timeout
        ):
            raise ValueError(
                f"expected_runtime_s must be in (0, {effective_timeout:g}], got"
                f" {self.expected_runtime_s}"
            )
        return self


class LambdaSpec(LambdaEntry):
    """A serialized `LambdaOp`, with the parser-owned marker flag and the op's own
    serialized keys, which a user entry cannot carry."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    clears_markers: StrictBool = Field(
        default=False, alias="_clears_markers", exclude_if=lambda flag: not flag
    )
    seed_step: StrictBool = Field(
        default=False, alias="_seed_step", exclude_if=lambda flag: not flag
    )
    undecoded_columns: list[StrictStr] | None = Field(
        default=None, alias="_undecoded_columns"
    )


def build_lambda_spec(
    fields: dict[str, Any], where: str, names: dict[str, str] | None = None
) -> LambdaSpec:
    """Validate one `LambdaOp` entry, naming the op and field in the error."""
    return validate_fields(LambdaSpec, fields, where, names)


def check_seed_mode(mode: PythonMode, where: str = "") -> None:
    """Refuse a seed on a mode whose function does not run once per row."""
    if mode not in SEED_MODES:
        modes = ", ".join(seeded.value for seeded in PythonMode if seeded in SEED_MODES)
        detail = (
            f"seed is available in modes ({modes}), where the function runs once per"
            f" row (got mode {mode.value!r})"
        )
        raise ValueError(f"{where}: {detail}" if where else detail)


def _serialize_fn(fn: Callable[..., Any]) -> str:
    """The source of a Python-authored Lambda, with its closure values inlined."""
    fn_serialized = (
        dill.source.getsource(fn)
        .replace("ops.SingleDtype", "str | list[dict[str, str]]")
        .replace("Message", "dict[str, str]")
        .replace(".role", "['role']")
        .replace(".content", "['content']")
    )
    if fn.__closure__:
        closure_vars = {}
        if fn.__code__.co_freevars:
            for var_name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
                try:
                    closure_vars[var_name] = cell.cell_contents
                except ValueError:
                    pass
        for var_name, var_value in closure_vars.items():
            pattern = r"\b" + re.escape(var_name) + r"\b"
            # Callable replacement: re.sub would otherwise interpret backslashes in
            # repr() as backrefs.
            replacement: str = repr(var_value)

            def _replace(_m: re.Match[str], r: str = replacement) -> str:
                return r

            fn_serialized = re.sub(pattern, _replace, fn_serialized)
    return fn_serialized


class SubmittedFunction:
    """Stand-in for a LambdaOp function that arrived as source text.

    A submitted graph carries caller-supplied code, which the server never
    executes in its own process: this holds the parse-validated source and
    refuses to be called. The code runs only as a FlowMesh ``python`` task
    (``runtime/python_step.py``).
    """

    def __init__(self, code: str, fn_name: str, seeded: bool = False) -> None:
        validate_source(code, fn_name, seeded)
        self.code = code
        self.__name__ = fn_name

    def __call__(self, args: tuple[SingleDtype, ...]) -> str:
        raise RuntimeError(
            f"LambdaOp function '{self.__name__}' was submitted as source; the"
            " server does not execute submitted code"
        )


@Op.registry.register("FormatOp")
class FormatOp(Op):
    template: str
    format_paths: dict[str, str]

    def __init__(
        self, template: str, *args: list[str] | Op, **kwargs: list[str] | Op
    ) -> None:
        format_args: list[int] = []
        format_kwargs: dict[str, int] = {}
        inputs: list[Op] = []

        for arg in args:
            arg = arg if isinstance(arg, Op) else DataOp(arg)
            try:
                i = inputs.index(arg)
                format_args.append(i)
            except ValueError:
                format_args.append(len(inputs))
                inputs.append(arg)

        for k, v in kwargs.items():
            v = v if isinstance(v, Op) else DataOp(v)
            try:
                i = inputs.index(v)
                format_kwargs[k] = i
            except ValueError:
                format_kwargs[k] = len(inputs)
                inputs.append(v)

        super().__init__(inputs)
        self.template = template
        self.format_paths = {}
        self._format_args = format_args
        self._format_kwargs = format_kwargs

    @property
    def format_args(self) -> list[Op]:
        return [self.inputs[i] for i in self._format_args]

    @property
    def format_kwargs(self) -> dict[str, Op]:
        return {k: self.inputs[i] for k, i in self._format_kwargs.items()}

    def _serialize(self) -> dict[str, Any]:
        format_args = [arg.id for arg in self.format_args]
        format_kwargs = {k: v.id for k, v in self.format_kwargs.items()}
        serialized = dict(
            template=self.template,
            format_args=format_args,
            format_kwargs=format_kwargs,
        )
        if self.format_paths:
            serialized["format_paths"] = self.format_paths
        return serialized

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        format_args = [other_ops[arg] for arg in data["format_args"]]
        format_kwargs = {k: other_ops[v] for k, v in data["format_kwargs"].items()}
        op = cls(data["template"], *format_args, **format_kwargs)
        op.format_paths = data.get("format_paths", {})
        return op


def format_op(template: str, *args: list[str] | Op, **kwargs: list[str] | Op) -> Op:
    return FormatOp(template, *args, **kwargs)


@Op.registry.register("LambdaOp")
class LambdaOp(Op):
    fn: RowLambdaFn | ListLambdaFn | ExpandLambdaFn | ReduceLambdaFn

    ON_FAIL_DEFAULT: ReduceOnFail = ReduceOnFail.FAIL_GROUP
    ON_EMPTY_DEFAULT: ExpandOnEmpty = ExpandOnEmpty.DROP

    def __init__(
        self,
        inputs: Sequence[list[str] | Op],
        fn: Callable[..., Any],
        code: str | None = None,
        mode: PythonMode = PythonMode.ROW,
        timeout_s: float | None = None,
        memory_mb: int | None = None,
        image: str | None = None,
        gpu: GpuRequest | None = None,
        expected_runtime_s: float | None = None,
        cache: bool | None = None,
        sample_value: Any | None = None,
        by: str | None = None,
        on_fail: ReduceOnFail | None = None,
        on_empty: ExpandOnEmpty | None = None,
        seed: KeySeed | NodeRead | None = None,
        clears_markers: bool = False,
        seed_step: bool = False,
        undecoded_columns: list[str] | None = None,
    ) -> None:
        input_ops: list[Op] = [
            inp if isinstance(inp, Op) else DataOp(inp) for inp in inputs
        ]
        super().__init__(input_ops)
        self.fn = fn
        self.sample_value = sample_value
        self.code = code or _serialize_fn(fn)
        self.spec = build_lambda_spec(
            {
                "fn_name": fn.__name__,
                "_code": self.code,
                "mode": mode,
                "by": by,
                "timeout_s": timeout_s,
                "memory_mb": memory_mb,
                "image": image,
                "gpu": gpu,
                "expected_runtime_s": expected_runtime_s,
                "cache": cache,
                "on_fail": on_fail,
                "on_empty": on_empty,
                "seed": seed,
                CLEARS_KEY: clears_markers,
                SEED_STEP_KEY: seed_step,
                UNDECODED_COLUMN_KEY: undecoded_columns,
            },
            "LambdaOp",
        )

    @property
    def mode(self) -> PythonMode:
        return self.spec.mode

    @property
    def by(self) -> str | None:
        return self.spec.by

    @property
    def timeout_s(self) -> float | None:
        return self.spec.timeout_s

    @property
    def memory_mb(self) -> int | None:
        return self.spec.memory_mb

    @property
    def image(self) -> str | None:
        return self.spec.image

    @property
    def gpu(self) -> GpuRequest | None:
        return self.spec.gpu

    @property
    def expected_runtime_s(self) -> float | None:
        return self.spec.expected_runtime_s

    @property
    def cache(self) -> bool | None:
        """Opt-in task caching; passed to FlowMesh only when set."""
        return self.spec.cache

    @property
    def on_fail(self) -> ReduceOnFail:
        """What a reduce group holding a failed record does."""
        return self.spec.on_fail or self.ON_FAIL_DEFAULT

    @property
    def on_empty(self) -> ExpandOnEmpty:
        """What a parent expanding to no children does."""
        return self.spec.on_empty or self.ON_EMPTY_DEFAULT

    @property
    def clears_markers(self) -> bool:
        """Parser-owned: set on generated router branches, never a workflow field."""
        return self.spec.clears_markers

    @property
    def undecoded_columns(self) -> Sequence[str]:
        """Parser-owned: the inputs a generated fan-out reads as they stand."""
        return self.spec.undecoded_columns or ()

    @property
    def takes_whole_columns(self) -> bool:
        """List and aligned Lambdas receive whole columns and return a list."""
        return self.mode in (PythonMode.LIST, PythonMode.ALIGNED)

    def _serialize(self) -> dict[str, Any]:
        data = self.spec.model_dump(by_alias=True, exclude_none=True)
        data["_inputs"] = [inp.id for inp in self.inputs]
        if self.sample_value is not None:
            data["sample_value"] = self.sample_value
        return data

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        spec = build_lambda_spec(data, f"LambdaOp '{data['_id']}'")
        try:
            fn: Callable[..., Any] = SubmittedFunction(
                spec.code, spec.fn_name, seeded=spec.seed is not None
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid LambdaOp function '{spec.fn_name}': {exc}"
            ) from exc
        op = cls(
            inputs=[other_ops[inp] for inp in data["_inputs"]],
            fn=fn,
            code=spec.code,
            mode=spec.mode,
            by=spec.by,
            timeout_s=spec.timeout_s,
            memory_mb=spec.memory_mb,
            image=spec.image,
            gpu=spec.gpu,
            expected_runtime_s=spec.expected_runtime_s,
            cache=spec.cache,
            sample_value=data.get("sample_value"),
            on_fail=spec.on_fail,
            on_empty=spec.on_empty,
            seed=spec.seed,
            clears_markers=spec.clears_markers,
            seed_step=spec.seed_step,
            undecoded_columns=spec.undecoded_columns,
        )
        return op


def lambda_op(inputs: list[list[str] | Op], fn: RowLambdaFn) -> LambdaOp:
    return LambdaOp(inputs, fn)
