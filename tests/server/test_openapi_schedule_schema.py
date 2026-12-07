"""The published ``POST /optimizer/schedule`` request must match what the
server accepts: a node keyed by its id in ``nodes`` carries no ``node_id``, and
its ``data_spec`` is an open object rather than the fieldless base."""

from typing import Any

import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from lumilake_server.routes import optimizer as optimizer_routes
from lumilake_server.runtime.runtime_ops import RuntimeOp


def _resolve(spec: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    """Follow a ``$ref`` chain down to its component."""
    while "$ref" in node:
        name = node["$ref"].rsplit("/", 1)[-1]
        node = spec["components"]["schemas"][name]
    return node


@pytest.fixture()
def request_schema() -> tuple[dict[str, Any], dict[str, Any]]:
    app = FastAPI()
    app.include_router(optimizer_routes.router)
    spec = app.openapi()
    body = spec["paths"]["/optimizer/schedule"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]
    return spec, _resolve(spec, body)


def test_published_node_leaves_out_the_node_id(
    request_schema: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    spec, request = request_schema
    graph = _resolve(spec, request["properties"]["graph"])
    node = _resolve(spec, graph["properties"]["nodes"]["additionalProperties"])
    assert "node_id" not in node["properties"]
    assert set(node["required"]) == {"task_type", "backend", "model"}


def test_published_node_data_spec_is_an_open_object(
    request_schema: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    spec, request = request_schema
    graph = _resolve(spec, request["properties"]["graph"])
    node = _resolve(spec, graph["properties"]["nodes"]["additionalProperties"])
    assert node["properties"]["data_spec"] == {"type": "object"}
    assert "data_spec" not in node["required"]


def test_in_process_data_spec_is_required() -> None:
    payload = {"node_id": "n1", "task_type": "python", "backend": "python"}
    with pytest.raises(ValidationError, match="data_spec"):
        RuntimeOp.model_validate({**payload, "model": ""})
