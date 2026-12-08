"""The parsers' one entry point: a submission's body, in its declared format."""

import json
from typing import Any

import yaml

from lumilake_server.parser.common import ParsedGraph
from lumilake_server.parser.n8n import parse_n8n_payload
from lumilake_server.parser.native import read_native_graph
from lumilake_server.parser.yaml_parser import parse_yaml_payload


class WorkflowFormatError(ValueError):
    """A body the declared format cannot decode."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


def decode_body(raw: str, workflow_format: str, idx: int) -> Any:
    """The Python value a JSON or YAML workflow string holds."""
    if workflow_format == "yaml":
        try:
            payload = yaml.safe_load(raw)
        except yaml.MarkedYAMLError as exc:
            mark = exc.problem_mark
            if mark is not None:
                raise WorkflowFormatError(
                    f"Invalid workflow YAML for index {idx} at line"
                    f" {mark.line + 1}, column {mark.column + 1}: {exc}",
                    status=400,
                ) from exc
            raise WorkflowFormatError(
                f"Invalid workflow YAML for index {idx}: {exc}", status=400
            ) from exc
        except yaml.YAMLError as exc:
            raise WorkflowFormatError(
                f"Invalid workflow YAML for index {idx}: {exc}", status=400
            ) from exc
        refuse_non_string_keys(payload, idx, "$")
        return payload
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WorkflowFormatError(
            f"Invalid workflow JSON for index {idx}: {exc}", status=400
        ) from exc


def decode_dynamic_spec(raw: str, idx: int) -> Any:
    """The Python value a dynamic workflow's YAML string holds."""
    try:
        return yaml.safe_load(raw)
    except yaml.MarkedYAMLError as exc:
        mark = exc.problem_mark
        if mark is not None:
            raise WorkflowFormatError(
                f"Invalid dynamic workflow YAML for index {idx} at line"
                f" {mark.line + 1}, column {mark.column + 1}: {exc}",
                status=400,
            ) from exc
        raise WorkflowFormatError(
            f"Invalid dynamic workflow YAML for index {idx}: {exc}", status=400
        ) from exc
    except yaml.YAMLError as exc:
        raise WorkflowFormatError(
            f"Invalid dynamic workflow YAML for index {idx}: {exc}", status=400
        ) from exc


def refuse_non_string_keys(value: Any, idx: int, path: str) -> None:
    """A YAML mapping read a key as a boolean or number, not a workflow key."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise WorkflowFormatError(
                    f"Invalid workflow YAML for index {idx}: mapping key {key!r}"
                    f" at {path} is not a string; quote the key",
                    status=400,
                )
            refuse_non_string_keys(item, idx, f"{path}.{key}")
    elif isinstance(value, list):
        for position, item in enumerate(value):
            refuse_non_string_keys(item, idx, f"{path}[{position}]")


def lower_plan_entries(
    entries: list[dict[str, Any]],
    inputs: dict[str, list[str]],
    graph_name: str,
    cleared_ids: tuple[str, ...] = (),
) -> ParsedGraph:
    """A round's op entries as one graph, lowered by the YAML parser."""
    return parse_yaml_payload(
        {
            "name": graph_name,
            "inputs": inputs,
            "ops": entries,
            "outputs": [],
        },
        cleared_ids=cleared_ids,
    )[graph_name]


def parse_workflow(
    workflow_format: str,
    workflow_payload: Any,
    batch_inputs: dict[str, list[str]],
    graph_name: str,
    idx: int,
    parser_scope: str | None,
) -> dict[str, ParsedGraph]:
    """The graphs one submitted body names, in its declared format."""
    if workflow_format == "n8n":
        return parse_n8n_payload(
            {
                "graphs": [
                    {
                        "workflow": workflow_payload,
                        "inputs": batch_inputs,
                        "name": graph_name,
                        "scope": parser_scope or graph_name,
                    }
                ]
            }
        )
    if workflow_format == "yaml":
        if not isinstance(workflow_payload, dict):
            raise WorkflowFormatError(
                f"YAML workflow at index {idx} must be a mapping at the top level"
            )
        document = {**workflow_payload}
        document["name"] = graph_name
        document["inputs"] = batch_inputs
        return parse_yaml_payload(document)
    if not isinstance(workflow_payload, dict):
        raise WorkflowFormatError(f"workflow payload at index {idx} must be an object")
    payload = workflow_payload
    if "graph" in workflow_payload:
        payload = {
            key: value for key, value in workflow_payload.items() if key != "inputs"
        }
    return {graph_name: read_native_graph(payload, batch_inputs)}
