"""Per-record store: entry format and signature digest.

An entry is one computed value at one logical address. Its object key is the
SHA-256 digest of the decisions that produce the value, so an object is trusted
only when the digest recorded inside it equals its key. Physical node ids, batch
ids, workers and row positions never enter the digest.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from lumilake_server.runtime.runtime_ops import RuntimeOp

RECORD_PREFIX = "records"
"""Archive key prefix every entry object lives under."""

DIGEST_VERSION = "lumilake-record-v1"

_MARKER_KEY = "_fail"


def canonical_json(value: Any) -> str:
    """One spelling for a JSON value, so equal values hash equally."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )


def key_text(value: Any) -> str:
    """A record key as the text its address carries: a string is its own text
    and any other JSON value is written canonically."""
    return value if isinstance(value, str) else canonical_json(value)


def digest_of(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def data_spec_dict(op: RuntimeOp) -> dict[str, Any]:
    """The op's data spec as the dict a worker receives."""
    return op.data_spec.model_dump(exclude_none=True)


def op_spec_digest(op: RuntimeOp, logical_names: Mapping[str, str]) -> str:
    """The op's computation: task, code, prompt, config, model and decoding.

    Node ids take their logical names, and a declared seed or per-row data stays
    out, so the digest is the same however the graph was sliced or ordered."""
    spec = {
        "task_type": op.task_type,
        "backend": op.backend,
        "model": op.model,
        "model_spec": _without_data(op.model_spec, logical_names),
        "inference_spec": _without_data(op.inference_spec, logical_names),
        "api_spec": _without_data(op.api_spec, logical_names),
        "output_enforcement": _without_data(op.output_enforcement, logical_names),
        "data_spec": _without_data_data_spec(data_spec_dict(op), logical_names),
    }
    return digest_of({"digest_version": DIGEST_VERSION, "spec": spec})


_SHAPE_KEYS = ("mode", "by", "join", "attach", "row_key")
"""The data-spec fields that say how an op reads its inputs."""


def op_namespace(op: RuntimeOp, logical_names: Mapping[str, str]) -> str:
    """A stored address's scope: the op's name and its own plan's read shape."""
    spec = _without_code(_without_data_data_spec(data_spec_dict(op), logical_names))
    shape = {key: spec[key] for key in _SHAPE_KEYS if key in spec}
    plan = spec.get("plan")
    if isinstance(plan, list):
        shape["plan"] = _plan_shape(plan)
    return digest_of(
        {
            "digest_version": DIGEST_VERSION,
            "op": logical_names.get(op.node_id, op.node_id),
            "reads": shape,
        }
    )


def _plan_shape(plan: Sequence[Any]) -> list[Any]:
    """Each plan entry's kind and the node it reads, without its rows."""
    return [
        (
            {
                "kind": entry.get("kind"),
                "node": entry.get("node"),
                "label": entry.get("label"),
            }
            if isinstance(entry, Mapping)
            else entry
        )
        for entry in plan
    ]


def _without_code(data_spec: Mapping[str, Any]) -> dict[str, Any]:
    """A data spec without the code it runs, which its signature already covers."""
    return {key: item for key, item in data_spec.items() if key != "code"}


_DATA_KEYS = frozenset({"items", "values"})
"""Fields that hold per-row data at the positions where a spec keeps them."""

_SECRET_KEYS = frozenset({"seed", "lumid_cfg"})
"""Fields that hold a seed or a credential wherever they sit."""

_LIST_TYPE = "list"
"""The data spec payload whose ``items`` are literal rows one per position."""

_PYTHON_TASK_TYPE = "python"
"""The task type that reads its rows through a plan instead of a list payload."""

_SAMPLING_TASKS = frozenset({"inference", "api"})
"""Task types whose decoding may draw tokens; classification takes an argmax
and every other task computes without a model."""


def literal_lists(op: RuntimeOp) -> list[list[Any]]:
    """Every literal rows list the op's data spec carries outside a python plan:
    each ``type: list`` payload's ``items`` and a top-level ``seeds`` list."""
    if op.task_type == _PYTHON_TASK_TYPE:
        return []
    spec = data_spec_dict(op)
    found: list[list[Any]] = []
    _collect_literal_rows(spec, found)
    seeds = spec.get("seeds")
    if isinstance(seeds, list):
        found.append(seeds)
    return found


def _collect_literal_rows(value: Any, found: list[list[Any]]) -> None:
    """Collect every literal rows list in a data spec side, in spec order."""
    if isinstance(value, Mapping):
        items = value.get("items")
        if value.get("type") == _LIST_TYPE and isinstance(items, list):
            found.append(items)
            return
        for item in value.values():
            _collect_literal_rows(item, found)
        return
    if isinstance(value, list):
        for item in value:
            _collect_literal_rows(item, found)


def _drop_literal_rows(value: Any) -> Any:
    """A data spec side without the literal rows it carries, in the same walk
    ``literal_lists`` collects them by."""
    if isinstance(value, Mapping):
        kept: dict[str, Any] = {}
        for key, item in value.items():
            if (
                key == "items"
                and value.get("type") == _LIST_TYPE
                and isinstance(item, list)
            ):
                continue
            kept[key] = _drop_literal_rows(item)
        return kept
    if isinstance(value, list):
        return [_drop_literal_rows(item) for item in value]
    return value


def _without_data_data_spec(
    data_spec: Mapping[str, Any], logical_names: Mapping[str, str]
) -> Any:
    """A data spec without the rows the task reads: a python step's ``items``
    and plan ``values``, every literal rows list and a top-level ``seeds`` list.
    A schema naming ``items`` elsewhere stays, because it changes the value.

    The spec's own ``node`` is the reference a list-fed model op reads, so it
    takes its logical name too, like every nested one."""
    dropped = frozenset({*_DATA_KEYS, "seeds"})
    kept: dict[str, Any] = {}
    for key, item in data_spec.items():
        if key in dropped:
            continue
        if key == "node" and isinstance(item, str):
            kept[key] = logical_names.get(item, item)
            continue
        if key == "plan" and isinstance(item, list):
            kept[key] = [
                (
                    _without_values(entry, logical_names)
                    if isinstance(entry, Mapping)
                    else _without_data(entry, logical_names)
                )
                for entry in item
                if not (isinstance(entry, Mapping) and entry.get("role") == "served")
            ]
            continue
        kept[key] = _drop_literal_rows(_without_data(item, logical_names))
    return kept


def _without_values(entry: Mapping[str, Any], logical_names: Mapping[str, str]) -> Any:
    """A plan entry without the rows it reads, its node reference named by the
    logical op so a sliced graph hashes the same."""
    kept: dict[str, Any] = {}
    for key, item in entry.items():
        if key == "values" or item is None:
            # A plan's rows differ per run.
            continue
        if key == "node" and isinstance(item, str):
            kept[key] = logical_names.get(item, item)
            continue
        kept[key] = _without_data(item, logical_names)
    return kept


def _without_data(value: Any, logical_names: Mapping[str, str]) -> Any:
    """Replace every node reference and drop every secret, recursively.

    A ``node`` reference becomes the logical op name the consumer knows, so a
    prefixed or sliced graph hashes the same, and a seed or credential drops
    wherever it sits. Every other field stays, including a schema's own
    ``items``: what the op computes depends on it."""
    if isinstance(value, Mapping):
        kept: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or key in _SECRET_KEYS:
                continue
            if key == "node" and isinstance(item, str):
                kept[key] = logical_names.get(item, item)
                continue
            kept[key] = _without_data(item, logical_names)
        return kept
    if isinstance(value, list):
        return [_without_data(item, logical_names) for item in value]
    return value


def declared_seed(op: RuntimeOp) -> int | None:
    """The seed the op itself declares, if any."""
    candidates: list[Any] = [
        op.inference_spec.get("seed"),
        data_spec_dict(op).get("seed"),
    ]
    body = op.api_spec.get("json")
    if isinstance(body, Mapping):
        candidates.append(body.get("seed"))
    for seed in candidates:
        if isinstance(seed, int) and not isinstance(seed, bool):
            return seed
    return None


def has_declared_seed(op: RuntimeOp) -> bool:
    """Whether the op names a seed; a sampling op that does not gets no
    reproducible realization."""
    return declared_seed(op) is not None


def samples(op: RuntimeOp) -> bool:
    """Whether the op draws tokens rather than decoding deterministically.

    Beam search wider than one or a zero temperature is deterministic, and an
    absent temperature is not, because the engine then samples at its own
    default. A hosted chat keeps its decoding in the request body rather than
    its inference spec, so that body is read too.
    """
    if op.task_type not in _SAMPLING_TASKS:
        return False
    specs: list[Mapping[str, Any]] = [op.inference_spec]
    body = op.api_spec.get("json")
    if isinstance(body, Mapping):
        specs.append(body)
    return not any(_decodes_deterministically(spec) for spec in specs)


def _decodes_deterministically(spec: Mapping[str, Any]) -> bool:
    """Whether a spec's decoder is fixed: beam search, or a zero temperature."""
    beams = spec.get("num_beams")
    if isinstance(beams, int) and not isinstance(beams, bool) and beams > 1:
        return True
    temperature = spec.get("temperature")
    return (
        isinstance(temperature, (int, float))
        and not isinstance(temperature, bool)
        and temperature == 0
    )


def is_marker(value: Any) -> bool:
    """Whether a value is a failed record's marker rather than a result: the
    object whose only key is ``_fail``, as the parse-op branch defines it."""
    return isinstance(value, dict) and list(value) == [_MARKER_KEY]


def marker_reason(value: Any) -> Any:
    return value.get(_MARKER_KEY) if isinstance(value, dict) else value


class RecordAddress(BaseModel):
    """Where a record is: its op, the spec that computed it, its key and round."""

    model_config = ConfigDict(extra="forbid")

    op: str
    record: str | None = None
    """``None`` for an op whose rows carry no logical key: one whole-op entry."""
    round: int = 0
    scope: str = ""
    """The index scope the op's address objects live under, set on a stored entry."""


class RecordRealization(BaseModel):
    """Which draw produced a record; absent for a deterministic op."""

    model_config = ConfigDict(extra="forbid")

    seed: int | None = None
    attempt: int | None = None
    production: str | None = None
    """Set beside the seed on a record no seed reproduces: the draw is unique to
    its production, so it never shares a key with another run's."""

    def is_absent(self) -> bool:
        return self.seed is None and self.attempt is None and self.production is None


class EffectVersions(BaseModel):
    """What the record depends on beyond its inputs and code."""

    model_config = ConfigDict(extra="forbid")

    unversioned: bool = False
    """Reads a source with no recorded snapshot upstream: never reusable."""

    value_version: str | None = None
    """An unversioned read's version: the value digest of the record it emitted."""

    revision: str | None = None
    """The model revision the record was computed with, when the op pins one."""
    image: str | None = None
    """The image the record ran in, when the op pins one: a standalone python
    task's declared image, the only image the dispatched task spec names."""


def model_revision(op: RuntimeOp) -> str | None:
    """The model revision the op's spec pins, if any: the engine source's own
    revision, as the model spec carries it."""
    source = op.model_spec.get("source")
    if not isinstance(source, Mapping):
        return None
    revision = source.get("revision")
    return revision if isinstance(revision, str) and revision else None


def op_image(op: RuntimeOp) -> str | None:
    """The image the op's task runs in, when its spec pins one: a standalone
    python step's declared image."""
    image = data_spec_dict(op).get("image")
    return image if isinstance(image, str) and image else None


def effect_versions(op: RuntimeOp, *, unversioned: bool = False) -> EffectVersions:
    """The versions a record of ``op`` depends on: its snapshot state, the model
    revision and the image the op itself pins."""
    return EffectVersions(
        unversioned=unversioned,
        revision=model_revision(op),
        image=op_image(op),
    )


class RecordSource(BaseModel):
    """The physical production of an entry: which job, round and task, where."""

    model_config = ConfigDict(extra="forbid")

    job: str
    round: int = 0
    task_id: str
    member_jobs: list[str] = Field(default_factory=list)
    """Every job id that shared the physical task; a record answered for each
    of them reads back from this entry."""


class InputMembership(BaseModel):
    """What one input contributed to a record: the ordered record keys it read,
    so an addition, a deletion or a re-route is visible beside the values."""

    model_config = ConfigDict(extra="forbid")

    node: str
    keys: list[str] = Field(default_factory=list)


class RecordEntry(BaseModel):
    """One stored record, written once to ``records/<digest>.json``."""

    model_config = ConfigDict(extra="forbid")

    digest: str
    address: RecordAddress
    spec_digest: str
    """The op spec digest the record was computed with, so a miss beside it
    names a differing spec ahead of a differing input."""
    status: Literal["ok", "failed"] = "ok"
    value: Any = None
    value_digest: str | None = None
    input_digests: list[str] = Field(default_factory=list)
    """The signature digests of the records this one read, in their defined
    order; lineage walks them back."""
    input_values: list[str] = Field(default_factory=list)
    """The value digests of those same records, in the same order. They enter
    the signature so a changed input value changes it."""
    member_keys: list[str] = Field(default_factory=list)
    """A group's member record keys, in the order it read them."""
    membership: list[InputMembership] = Field(default_factory=list)
    """Each input's ordered record keys, and a route branch's received keys, so
    a consumer names the membership it read, not only the values."""
    realization: RecordRealization = Field(default_factory=RecordRealization)
    versions: EffectVersions = Field(default_factory=EffectVersions)
    source: RecordSource
    written_at: float

    def body(self) -> bytes:
        return canonical_json(self.model_dump(mode="json")).encode("utf-8")

    @classmethod
    def from_body(cls, body: bytes) -> Self:
        return cls.model_validate(json.loads(body.decode("utf-8")))


def membership_of(
    inputs: Sequence[tuple[str, Sequence[str | None]]],
) -> list[InputMembership]:
    """Each input's ordered record keys; an input with no node name or no key
    anywhere is left out, so a whole-op or literal input adds no membership."""
    found: list[InputMembership] = []
    for node, keys in inputs:
        ordered = [key for key in keys if key is not None]
        if node and ordered:
            found.append(InputMembership(node=node, keys=ordered))
    return found


def _record_body(
    *,
    spec_digest: str,
    address: RecordAddress,
    input_digests: list[str],
    input_values: list[str],
    realization: RecordRealization,
    versions: EffectVersions,
    membership: list[InputMembership] | None = None,
) -> dict[str, Any]:
    """What a record's key covers, before the status tells a success from a
    failure."""
    return {
        "digest_version": DIGEST_VERSION,
        "spec": spec_digest,
        "address": address.model_dump(mode="json", exclude={"spec", "scope"}),
        "inputs": input_digests,
        "input_values": input_values,
        "membership": [group.model_dump(mode="json") for group in membership or []],
        "realization": realization.model_dump(mode="json"),
        "versions": versions.model_dump(mode="json"),
    }


def entry_digest(
    *,
    spec_digest: str,
    address: RecordAddress,
    input_digests: list[str],
    input_values: list[str],
    realization: RecordRealization,
    versions: EffectVersions,
    membership: list[InputMembership] | None = None,
) -> str:
    """The signature digest: the key of the record these inputs decide.

    It covers the op spec, the record address, each input record's signature,
    the value that input returned, each input's ordered record keys, the
    realization and the effect versions. A consumer that probed before running
    can compute it. An input record's own signature names what that input read,
    so recomputing an input with changed inputs gives it a new signature even
    when its value comes out equal, and its consumers' signatures change with
    it: the key cuts off by signature, never by value."""
    return digest_of(
        _record_body(
            spec_digest=spec_digest,
            address=address,
            input_digests=input_digests,
            input_values=input_values,
            realization=realization,
            versions=versions,
            membership=membership,
        )
    )


def failed_record_digest(
    *,
    spec_digest: str,
    address: RecordAddress,
    input_digests: list[str],
    input_values: list[str],
    realization: RecordRealization,
    versions: EffectVersions,
    membership: list[InputMembership] | None = None,
) -> str:
    """A failed attempt's key: the success key's own inputs, realization and
    versions, with the status added, so it never answers a request for a
    success and two failures on different inputs never share a key."""
    return digest_of(
        {
            **_record_body(
                spec_digest=spec_digest,
                address=address,
                input_digests=input_digests,
                input_values=input_values,
                realization=realization,
                versions=versions,
                membership=membership,
            ),
            "status": "failed",
        }
    )


def entry_object_name(digest: str) -> str:
    return f"{RECORD_PREFIX}/{digest}.json"


def index_object_name(job_id: str) -> str:
    return f"{RECORD_PREFIX}/jobs/{job_id}.json"


def address_object_name(scope: str, record: str | None, round_number: int) -> str:
    """One record's address object: the newest entry written there."""
    address = digest_of({"record": address_text(record)})
    return f"{RECORD_PREFIX}/addresses/{scope}/{round_number}/{address}.json"


class RecordIndexEntry(BaseModel):
    """One entry a job's index lists."""

    model_config = ConfigDict(extra="forbid")

    op: str
    record: str | None = None
    round: int = 0
    digest: str
    inputs: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """A whole-op record's input identity: the digest of its ordered input
    signatures, so the job's several whole-op records over different inputs
    are told apart. A keyed record's is ``None``, and its row omits the field."""


class RecordIndex(BaseModel):
    """A job's entries, by op, key and round, so a lineage read needs no scan.

    Each batch loads the object at ``records/jobs/<job id>.json`` once per
    member job, merges that member's additions and saves it once.
    """

    model_config = ConfigDict(extra="forbid")

    job: str
    entries: list[RecordIndexEntry] = Field(default_factory=list)

    def body(self) -> bytes:
        return canonical_json(self.model_dump(mode="json")).encode("utf-8")

    @classmethod
    def from_body(cls, body: bytes) -> Self:
        return cls.model_validate(json.loads(body.decode("utf-8")))

    def rounds(self) -> list[int]:
        return sorted({entry.round for entry in self.entries})

    def find(
        self, *, op: str, record: str | None, round_number: int
    ) -> list[RecordIndexEntry]:
        """Every row at one op, key and round: one for a keyed record, and one
        per input identity for a whole-op record the job stored over several
        inputs, in index order."""
        return [
            entry
            for entry in self.entries
            if entry.op == op and entry.record == record and entry.round == round_number
        ]


class RecordAddressEntry(BaseModel):
    """The newest digest written at one logical address."""

    model_config = ConfigDict(extra="forbid")

    digest: str
    written_at: float

    def body(self) -> bytes:
        return canonical_json(self.model_dump(mode="json")).encode("utf-8")

    @classmethod
    def from_body(cls, body: bytes) -> Self:
        return cls.model_validate(json.loads(body.decode("utf-8")))


def address_text(record: str | None) -> str:
    """A record's key as the address index names it; the whole op is ``""``."""
    return "" if record is None else record


def row_key(value: Any, paths: str | Sequence[str]) -> str | None:
    """The record key a row carries at one path or a list of paths, as text; a
    JSON string row is decoded first, and a path that resolves to ``None``
    gives ``None`` for the whole key, as a join's composite key does."""
    named = [paths] if isinstance(paths, str) else paths
    found = [path_value(value, path) for path in named]
    if not found or any(part is None for part in found):
        return None
    if len(found) == 1:
        one = found[0]
        return one if isinstance(one, str) else canonical_json(one)
    return canonical_json(found)


def path_value(value: Any, path: str) -> Any:
    """A row's value at ``path``, or ``None`` when the path does not resolve."""
    current: Any = value
    for part in [part for part in path.split(".") if part]:
        if isinstance(current, str):
            try:
                current = json.loads(current)
            except ValueError:
                return None
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current
