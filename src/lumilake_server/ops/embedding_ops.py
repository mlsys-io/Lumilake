from typing import Any

from lumilake_server.common import GenerationConfig
from lumilake_server.ops.data_ops import DataOp, DataSpec
from lumilake_server.ops.llm_ops import LLMOp, LLMSpec
from lumilake_server.ops.ops import Op


def _is_nonempty_text(text: Any) -> bool:
    return isinstance(text, str) and bool(text.strip())


def _as_text_list(content: str | list[str]) -> list[str]:
    if isinstance(content, str):
        items = [content]
    else:
        items = list(content)
    if not items or not all(_is_nonempty_text(text) for text in items):
        raise ValueError("EmbeddingOp requires non-empty text input")
    return items


class EmbeddingOp(LLMOp):
    """Op that embeds text with a FlowMesh-served embedding model.

    Output is one vector per input text; config carries the model id plus
    optional vLLM engine kwargs (``gpu_memory_utilization``,
    ``tensor_parallel_size``).
    """

    spec: LLMSpec

    def __init__(self, content: str | list[str] | Op, spec: LLMSpec) -> None:
        content_op = (
            content
            if isinstance(content, Op)
            else DataOp(DataSpec(data=_as_text_list(content)))
        )
        super().__init__([content_op], spec)

    @property
    def content(self) -> Op:
        return self.inputs[0]

    def _serialize(self) -> dict[str, Any]:
        return self.spec.with_revision(
            dict(
                content=self.content.id,
                config=self.spec.config.model_dump(),
                cacheable=self.spec.cacheable,
            )
        )


def embedding(
    content: str | list[str] | Op,
    config: GenerationConfig | None = None,
    cacheable: bool = False,
    revision: str | None = None,
) -> EmbeddingOp:
    """Embed text through a FlowMesh embedding model."""
    spec = LLMSpec(
        config=config or GenerationConfig.from_env(),
        cacheable=cacheable,
        revision=revision,
    )
    return EmbeddingOp(content, spec)
