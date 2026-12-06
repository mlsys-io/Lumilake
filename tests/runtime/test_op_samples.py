"""Each op class declares whether its output is a random draw."""

import pytest

from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import Message
from lumilake_server.ops import (
    LLMChatOp,
    Op,
    OpMessage,
    embedding,
    image_generation,
    lambda_op,
    llm_chat,
    llm_completion,
)

_MODEL = "model-a"


def _chat(temperature: float | None = None, num_beams: int | None = None) -> LLMChatOp:
    return llm_chat(
        [OpMessage(role="user", content="hi")],
        config=GenerationConfig(
            model=_MODEL, temperature=temperature, num_beams=num_beams
        ),
    )


def _echo(rows: tuple[str | list[Message], ...]) -> str:
    return str(rows[0])


@pytest.mark.parametrize(
    ("op", "samples"),
    [
        pytest.param(_chat(), True, id="absent-temperature"),
        pytest.param(_chat(temperature=0.0), False, id="greedy"),
        pytest.param(_chat(temperature=0.7), True, id="sampled"),
        pytest.param(_chat(temperature=0.7, num_beams=4), False, id="beam"),
        pytest.param(
            llm_completion("hi", GenerationConfig(model=_MODEL)),
            True,
            id="completion",
        ),
        pytest.param(
            image_generation("a cat", GenerationConfig(model=_MODEL)),
            True,
            id="image",
        ),
        pytest.param(
            embedding("text", GenerationConfig(model=_MODEL)), False, id="embedding"
        ),
        pytest.param(lambda_op([["a"]], _echo), False, id="lambda"),
    ],
)
def test_samples_is_a_property_of_the_op(op: Op, samples: bool) -> None:
    assert op.samples is samples
