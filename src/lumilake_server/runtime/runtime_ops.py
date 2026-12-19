from collections.abc import Mapping
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    WithJsonSchema,
    field_serializer,
)
from pydantic.json_schema import SkipJsonSchema

from lumilake_server.data_specs import DataSpecModel, parse_data_spec
from lumilake_server.runtime.memo_types import MemoFingerprint, ReuseIneligible
from lumilake_server.runtime.worker_capability import (
    model_spec_gpu_memory_utilization,
)


def _published_op_schema(schema: dict[str, Any], _model: type[BaseModel]) -> None:
    """A boundary payload may leave ``data_spec`` out; the graph fills it from
    the task type, so the published node keeps it optional."""
    required = schema.get("required")
    if required is not None and "data_spec" in required:
        required.remove("data_spec")


class RuntimeOp(BaseModel):
    """One node of a runtime graph: its task type, backend, model and the
    typed spec it carries. The graph holds the node id as its dict key, so a
    serialized op leaves ``node_id`` out."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", json_schema_extra=_published_op_schema
    )

    node_id: SkipJsonSchema[str] = Field(exclude=True)
    task_type: str
    backend: str
    model: str
    data_spec: Annotated[DataSpecModel, WithJsonSchema({"type": "object"})]
    model_spec: dict[str, Any] = Field(default_factory=dict)
    inference_spec: dict[str, Any] = Field(default_factory=dict)
    api_spec: dict[str, Any] = Field(default_factory=dict)
    output_enforcement: dict[str, Any] | None = None
    dependencies: tuple[str, ...] = ()
    output_spec: dict[str, Any] | None = None
    condition: dict[str, str] | None = None
    skip_when_all_inputs_empty: bool = False
    samples: bool = False
    reuse: bool = Field(default=True, exclude_if=lambda flag: flag)
    memo: MemoFingerprint | ReuseIneligible | None = Field(default=None, exclude=True)

    @property
    def model_key(self) -> tuple[str, str, str]:
        return (self.task_type, self.backend, self.model)

    @property
    def gpu_memory_utilization(self) -> float | None:
        """The fraction of a card this op's engine reserves, or ``None``."""
        return model_spec_gpu_memory_utilization(self.model_spec)

    @field_serializer("data_spec")
    def _dump_data_spec(self, data_spec: DataSpecModel) -> Any:
        """The spec's own fields, since the field is typed as the fieldless base."""
        return data_spec.model_dump(mode="json", exclude_none=True)

    def serialize(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"node_id"}, exclude_none=True)

    @classmethod
    def deserialize(cls, node_id: str, payload: Mapping[str, Any]) -> Self:
        """Build the op from its serialized payload, validating its data spec."""
        fields = dict(payload)
        task_type = fields["task_type"]
        return cls.model_validate(
            {
                **fields,
                "node_id": node_id,
                "data_spec": parse_data_spec(task_type, fields.get("data_spec", {})),
                "dependencies": tuple(fields.get("dependencies", ())),
            }
        )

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
