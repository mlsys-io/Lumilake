from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    ValidationError,
    field_validator,
)

from lumilake_server.ops.data_ops import DataOp
from lumilake_server.ops.ops import Op
from lumilake_server.ops.spec_validation import validate_fields

MAX_RETRIES = 10
MAX_CONCURRENCY = 8


class HttpFetchConfig(BaseModel):
    """Bounded HTTP fetch settings for ``HttpFetchOp``."""

    model_config = ConfigDict(extra="forbid")

    headers: dict[str, str] = Field(default_factory=dict)
    timeout_sec: StrictFloat | StrictInt = 30.0
    retries: StrictInt = 2
    max_concurrency: StrictInt = 8
    fail_open: StrictBool = False
    request_delay_sec: StrictFloat | StrictInt = 0.0

    @field_validator("timeout_sec")
    @classmethod
    def _positive_timeout(
        cls, value: StrictFloat | StrictInt
    ) -> StrictFloat | StrictInt:
        if value <= 0:
            raise ValueError("HttpFetchOp timeout_sec must be greater than zero")
        return value

    @field_validator("retries")
    @classmethod
    def _retries_in_range(cls, value: int) -> int:
        if not 0 <= value <= MAX_RETRIES:
            raise ValueError(f"HttpFetchOp retries must be between 0 and {MAX_RETRIES}")
        return value

    @field_validator("max_concurrency")
    @classmethod
    def _concurrency_in_range(cls, value: int) -> int:
        if not 1 <= value <= MAX_CONCURRENCY:
            raise ValueError(
                "HttpFetchOp max_concurrency must be between 1 and "
                f"{MAX_CONCURRENCY}"
            )
        return value

    @field_validator("request_delay_sec")
    @classmethod
    def _delay_non_negative(
        cls, value: StrictFloat | StrictInt
    ) -> StrictFloat | StrictInt:
        if value < 0:
            raise ValueError("HttpFetchOp request_delay_sec must be non-negative")
        return value

    def to_dict(self) -> dict[str, Any]:
        return {
            "headers": self.headers.copy(),
            "timeout_sec": self.timeout_sec,
            "retries": self.retries,
            "max_concurrency": self.max_concurrency,
            "fail_open": self.fail_open,
            "request_delay_sec": self.request_delay_sec,
        }


class HttpFetchSpec(BaseModel):
    """One ``HttpFetchOp`` entry's declared request: its url template, method,
    params and body, plus the fetch config."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    url: str
    method: str = "GET"
    params: dict[str, Any] | None = None
    body: dict[str, Any] | None = None
    config: dict[str, Any] = Field(default_factory=dict)


def build_http_fetch_spec(fields: dict[str, Any], where: str) -> HttpFetchSpec:
    """Validate one `HttpFetchOp` entry, naming the op and field in the error."""
    return validate_fields(HttpFetchSpec, fields, where)


def _config_error(exc: ValidationError) -> str:
    """One config field's message, without the model wrapper pydantic adds."""
    error = exc.errors(include_url=False)[0]
    message = error["msg"].removeprefix("Value error, ")
    field = ".".join(str(part) for part in error["loc"])
    return f"{field}: {message}" if field else message


@Op.registry.register("HttpFetchOp")
class HttpFetchOp(Op):
    """Fetch JSON over HTTP once per input row.

    ``url``, optional ``params``, and optional ``body`` are templates in which
    ``{query}`` is replaced by each row's value; any other brace pair is sent
    literally. The executor issues one FlowMesh API request per input row and
    returns one result row for each request.
    """

    spec: HttpFetchSpec

    def __init__(self, query: str | list[str] | Op, spec: HttpFetchSpec) -> None:
        try:
            config = HttpFetchConfig(**spec.config)
        except ValidationError as exc:
            raise ValueError(f"HttpFetchOp config: {_config_error(exc)}") from exc
        url = spec.url.strip()
        method = spec.method.upper()
        validate_fetch_request(url, method, spec.params, spec.body)
        query_op = (
            query if isinstance(query, Op) else DataOp(data=_as_query_list(query))
        )
        super().__init__([query_op])
        self.spec = spec
        self.config = config
        self._url = url
        self._method = method

    @property
    def query(self) -> Op:
        return self.inputs[0]

    result_path = "items.json"

    @property
    def row_source(self) -> Op:
        return self.query

    def _serialize(self) -> dict[str, Any]:
        spec = self.spec
        payload: dict[str, Any] = {
            "url": self._url,
            "method": self._method,
            "query": self.query.id,
            "config": self.config.to_dict(),
        }
        if spec.params is not None:
            payload["params"] = spec.params
        if spec.body is not None:
            payload["body"] = spec.body
        return payload

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        spec = build_http_fetch_spec(
            {
                "url": data["url"],
                "method": data["method"],
                "params": data.get("params"),
                "body": data.get("body"),
                "config": data["config"],
            },
            f"HttpFetchOp '{data['_id']}'",
        )
        return cls(other_ops[data["query"]], spec)


def _as_query_list(query: str | list[str]) -> list[str]:
    values = [query] if isinstance(query, str) else query
    if not values or not all(
        isinstance(value, str) and value.strip() for value in values
    ):
        raise ValueError("HttpFetchOp query input must contain non-empty strings")
    return values


def validate_fetch_request(
    url: str,
    method: str,
    params: Any,
    body: Any,
    *,
    where: str = "HttpFetchOp",
) -> None:
    """Check an HTTP fetch's request template, naming the op in ``where``.

    The parser and the constructor both call this, so a YAML job and a
    constructed op reject the same requests with the same message.
    """
    if not url:
        raise ValueError(f"{where} requires a non-empty url template")
    if method not in {"GET", "POST"}:
        raise ValueError(f"{where} method must be GET or POST")
    if params is not None and not isinstance(params, dict):
        raise ValueError(f"{where} params must be a mapping")
    if not any(contains_query_placeholder(value) for value in (url, params, body)):
        raise ValueError(f"{where} requires '{{query}}' in url, params, or body")
    if method == "POST" and body is None:
        raise ValueError(f"{where} POST requires a body")


def contains_query_placeholder(value: Any) -> bool:
    """Whether a URL, params, or body template contains ``{query}``."""
    if isinstance(value, str):
        return "{query}" in value
    if isinstance(value, dict):
        return any(contains_query_placeholder(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_query_placeholder(item) for item in value)
    return False


def http_fetch(
    url: str,
    query: str | list[str] | Op,
    config: HttpFetchConfig | None = None,
    method: str = "GET",
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
) -> HttpFetchOp:
    """Fetch JSON over HTTP once per input row."""
    spec = HttpFetchSpec(
        url=url,
        method=method,
        params=params,
        body=body,
        config=(config or HttpFetchConfig()).to_dict(),
    )
    return HttpFetchOp(query, spec)
