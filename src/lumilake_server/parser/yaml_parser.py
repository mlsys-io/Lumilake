"""Parse a Lumilake-native YAML workflow spec into typed graphs.

Each list entry under ``ops:`` maps directly to a Lumilake op (``DataOp``,
``LLMChatOp``, ``FormatOp``, ...). The document is validated once, lowered
into the shared op entries, and returned as ``{graph_name: ParsedGraph}``.

```yaml
name: example_workflow            # optional top-level name
inputs:                           # workflow-level inputs -> InputOps
  query: ["NVDA", "TSLA"]         #   name -> list[str]
ops:
  - id: retrieve                  # unique id per op
    op: DataRetrievalOp           # registered Op class name
    inputs: [query]               # references to other op ids (or input names)
    data_spec:                    # op-specific fields are passed through
      type: lumid
      mode: s3
      template: docs/{entity}.json
      params:
        - label: entity
          node: query             # `node:` names an input/op id by user-facing id
          path: data
  - id: summarize
    op: LLMChatOp
    inputs: [retrieve]
    messages:
      - role: system
        content: "Summarize the documents the user provides."
      - role: user
        content: retrieve         # bare user-id -> implicit FormatOp wraps
                                  # the referenced op's output as this message
    config:
      model: meta-llama/Llama-3.1-8B-Instruct
      temperature: 0.2
outputs:
  - name: summary                 # output name (becomes InputOp("name"))
    ref: summarize                # id of the op whose value to expose
```

## Referencing upstream ops inside a message

Inline `messages:` content is either:

1. **Literal text**: passed through verbatim, no placeholder substitution.
2. **A bare user-facing id** (as in the example above: `content: retrieve`).
   The parser recognises that the string resolves to another op in the
   workflow and synthesizes an implicit `FormatOp` that wires that op's
   output as the message body.

For **templated composition** that interpolates multiple upstream outputs
(`"Summarize: {docs}"`, etc.), declare an explicit `FormatOp` and
reference it from the message:

```yaml
ops:
  - id: prompt
    op: FormatOp
    inputs: [retrieve]
    template: "Summarize these documents:\n{docs}"
    format_kwargs:
      docs: retrieve              # key -> user-facing id of the upstream op
  - id: summarize
    op: LLMChatOp
    inputs: [prompt]
    messages:
      - role: user
        content: prompt           # references the FormatOp above
    config: { model: meta-llama/Llama-3.1-8B-Instruct }
```

`LLMChatOp` has no `{placeholder}` substitution of its own; all templating is
done by upstream `FormatOp`s.

Supported op types: ``InputOp`` (auto-generated from ``inputs:`` block),
``DataOp``, ``DataRetrievalOp``, ``MessageOp``, ``LLMChatOp``,
``LLMCompletionOp``, ``LLMVisionOp``, ``ImageGenerationOp``, ``EmbeddingOp``,
``FormatOp``, ``LambdaOp``, ``RouterOp``, ``JoinOp``, ``RepeatOp``, ``OutputOp``
(auto-generated from ``outputs:`` block). ``RouterOp`` and ``RepeatOp`` are
expanded before any graph is built.

Users with an existing n8n workflow should submit it as
``Workflow-Format: n8n`` rather than transliterating it into YAML; no
YAML equivalent of the n8n wire format exists in this parser.
"""

from typing import Any

import yaml

from lumilake_server.ops.spec_validation import validate_fields
from lumilake_server.parser.common import ParsedGraph, WorkflowSeed
from lumilake_server.parser.lowering import lower_workflow
from lumilake_server.parser.yaml_workflow import read_workflow


def parse_yaml_payload(
    payload: dict | str, *, round_number: int | None = None
) -> dict[str, ParsedGraph]:
    """Parse a Lumilake YAML workflow spec into typed graphs.

    Args:
        payload: Either the raw YAML text, or an already-parsed dict.
        round_number: The dynamic round the ops run in, when they run inside
            one; a key-form seed derives its draw from it.

    Returns:
        ``{graph_name: ParsedGraph}``, matching ``parse_n8n_payload``.

    Raises:
        ValueError: on any schema, reference or duplicate id problem.
    """
    document = _coerce_to_dict(payload)
    workflow = read_workflow(document)
    job_seed = validate_fields(WorkflowSeed, document, "workflow").seed
    graph = lower_workflow(
        workflow.ops,
        workflow.inputs,
        workflow.outputs,
        workflow.graph_name,
        job_seed=job_seed,
        round_number=round_number,
    )
    return {workflow.graph_name: graph}


class YamlParseError(ValueError):
    """``ValueError`` subclass that preserves PyYAML's source location.

    ``MarkedYAMLError`` (PyYAML's error superclass for parse-time failures)
    carries a ``problem_mark`` with one-based ``line`` / ``column`` indices
    pointing at the offending token. The caller can surface both in an error
    response without re-parsing the message.
    """

    def __init__(self, message: str, *, line: int | None, column: int | None) -> None:
        super().__init__(message)
        self.line = line
        self.column = column


def _coerce_to_dict(payload: dict | str) -> dict[str, Any]:
    if isinstance(payload, str):
        try:
            loaded = yaml.safe_load(payload)
        except yaml.MarkedYAMLError as exc:
            mark = exc.problem_mark
            if mark is not None:
                line = mark.line + 1
                column = mark.column + 1
                message = f"Invalid YAML at line {line}, column {column}: {exc}"
                raise YamlParseError(message, line=line, column=column) from exc
            raise YamlParseError(
                f"Invalid YAML: {exc}", line=None, column=None
            ) from exc
        except yaml.YAMLError as exc:
            raise YamlParseError(
                f"Invalid YAML: {exc}", line=None, column=None
            ) from exc
        if not isinstance(loaded, dict):
            raise ValueError("YAML workflow must be a mapping at the top level")
        return loaded
    if isinstance(payload, dict):
        return payload
    raise ValueError("YAML workflow payload must be a string or dict")
