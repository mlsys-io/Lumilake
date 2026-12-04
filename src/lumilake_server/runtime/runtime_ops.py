from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field

from lumilake_server.data_specs import DataSpecModel, parse_data_spec
from lumilake_server.runtime.worker_capability import (
    model_spec_gpu_memory_utilization,
)


class RuntimeOpSchema(BaseModel):
    """Pydantic schema for a serialized ``RuntimeOp``.

    The dataclass below stays the in-process representation. This model
    is used at boundaries (HTTP, IPC) to enforce field shape, types,
    required fields, and reject unknown keys.
    """

    model_config = ConfigDict(extra="forbid")

    task_type: str
    backend: str
    model: str
    data_spec: dict[str, Any] = Field(default_factory=dict)
    model_spec: dict[str, Any] = Field(default_factory=dict)
    inference_spec: dict[str, Any] = Field(default_factory=dict)
    api_spec: dict[str, Any] = Field(default_factory=dict)
    output_enforcement: dict[str, Any] | None = None
    dependencies: list[str] = Field(default_factory=list)
    output_spec: dict[str, Any] | None = None
    condition: dict[str, str] | None = None
    skip_when_all_inputs_empty: bool = False
    samples: bool = False


@dataclass(frozen=True)
class RuntimeOp:
    node_id: str
    task_type: str
    backend: str
    model: str
    data_spec: DataSpecModel
    model_spec: dict[str, Any]
    inference_spec: dict[str, Any]
    api_spec: dict[str, Any] = field(default_factory=dict)
    output_enforcement: dict[str, Any] | None = None
    dependencies: tuple[str, ...] = ()
    output_spec: dict[str, Any] | None = None
    condition: dict[str, str] | None = None
    skip_when_all_inputs_empty: bool = False
    samples: bool = False

    @property
    def model_key(self) -> tuple[str, str, str]:
        return (self.task_type, self.backend, self.model)

    @property
    def gpu_memory_utilization(self) -> float | None:
        """The fraction of a card this op's engine reserves, or ``None``."""
        return model_spec_gpu_memory_utilization(self.model_spec)

    def serialize(self) -> dict[str, Any]:
        return RuntimeOpSchema(
            task_type=self.task_type,
            backend=self.backend,
            model=self.model,
            data_spec=self.data_spec.model_dump(mode="json", exclude_none=True),
            model_spec=self.model_spec,
            inference_spec=self.inference_spec,
            api_spec=self.api_spec,
            output_enforcement=self.output_enforcement,
            dependencies=list(self.dependencies),
            output_spec=self.output_spec,
            condition=self.condition,
            skip_when_all_inputs_empty=self.skip_when_all_inputs_empty,
            samples=self.samples,
        ).model_dump(exclude_none=True)

    @classmethod
    def from_schema(cls, node_id: str, schema: RuntimeOpSchema) -> Self:
        """Build the op from its serialized schema, validating its data spec."""
        return cls(
            node_id=node_id,
            task_type=schema.task_type,
            backend=schema.backend,
            model=schema.model,
            data_spec=parse_data_spec(schema.task_type, schema.data_spec),
            model_spec=schema.model_spec,
            inference_spec=schema.inference_spec,
            api_spec=schema.api_spec,
            output_enforcement=schema.output_enforcement,
            dependencies=tuple(schema.dependencies),
            output_spec=schema.output_spec,
            condition=schema.condition,
            skip_when_all_inputs_empty=schema.skip_when_all_inputs_empty,
            samples=schema.samples,
        )

    @classmethod
    def deserialize(cls, node_id: str, payload: Mapping[str, Any]) -> Self:
        return cls.from_schema(node_id, RuntimeOpSchema.model_validate(payload))

    def to_flowmesh_node(self) -> dict[str, Any]:
        spec_payload: dict[str, Any] = {
            "taskType": self.task_type,
            "data": self.data_spec.model_dump(mode="json", exclude_none=True),
        }
        if self.task_type == "api":
            spec_payload["api"] = self.api_spec
        elif self.task_type in {
            "inference",
            "diffusion",
            "embedding",
            "classification",
            "omni_text2image",
        }:
            spec_payload["model"] = self.model_spec
        if self.task_type in {"inference", "diffusion", "omni_text2image"}:
            spec_payload["inference"] = self.inference_spec
        if self.output_enforcement is not None:
            spec_payload["output_enforcement"] = self.output_enforcement
        spec: dict[str, Any] = {
            "name": self.node_id,
            "spec": spec_payload,
        }
        # FlowMesh requires condition.node in dependsOn — it gates on the
        # task's result.
        deps: list[str] = [*self.dependencies]
        if self.condition is not None and self.condition["node"] not in deps:
            deps.append(self.condition["node"])
        if deps:
            spec["dependsOn"] = deps
        if self.output_spec:
            spec["spec"]["output"] = self.output_spec
        if self.condition:
            spec["spec"]["condition"] = self.condition
        if self.skip_when_all_inputs_empty:
            spec["spec"]["skipWhenAllInputsEmpty"] = True
        return spec
