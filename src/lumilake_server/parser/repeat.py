"""The ``RepeatOp`` construct: a fixed-count repeat, unrolled before any id."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from lumilake_server.parser.keyed_seed import keyed_seed

from .constructs import (
    INPUT_REF,
    MAX_UNROLLED,
    ChatDoc,
    CompletionDoc,
    DocumentOp,
    EmbeddingDoc,
    ImageGenDoc,
    RepeatOp,
    RouterOp,
    VisionDoc,
)

__all__ = [
    "INPUT_REF",
    "CopyIdentity",
    "References",
    "Scoped",
    "Unrolled",
    "unroll_repeats",
]

_SEEDED_DOCS: tuple[
    type[ChatDoc],
    type[CompletionDoc],
    type[VisionDoc],
    type[ImageGenDoc],
    type[EmbeddingDoc],
] = (ChatDoc, CompletionDoc, VisionDoc, ImageGenDoc, EmbeddingDoc)
"""The document ops whose ``config`` carries a literal sampling seed."""


class Scoped(Mapping[str, str]):
    """A parser id map with one op's scoped names in front of it."""

    def __init__(
        self,
        ids: Mapping[str, str],
        where: str,
        body_owner: dict[str, str],
        names: dict[str, str],
        own: str | None,
    ) -> None:
        self._ids = ids
        self._where = where
        self._body_owner = body_owner
        self._names = names
        self._own = own

    def target(self, ref: Any) -> Any:
        """The id ``ref`` names in this op's scope, before id derivation."""
        if not isinstance(ref, str):
            return ref
        if ref == self._own:
            raise ValueError(f"RepeatOp '{self._own}' body reads its own id")
        if ref in self._names:
            return self._names[ref]
        if ref == INPUT_REF:
            raise ValueError(f"{self._where} may not read '{INPUT_REF}'")
        owner = self._body_owner.get(ref)
        if owner is not None:
            raise ValueError(f"{self._where} reads '{ref}', a body id of '{owner}'")
        return ref

    def __getitem__(self, ref: str) -> str:
        return self._ids[self.target(ref)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._ids)

    def __len__(self) -> int:
        return len(self._ids)


References = Callable[[Mapping[str, str], str, str], Scoped]


class CopyIdentity(NamedTuple):
    """One copy's seed identity: the repeat, its one-based iteration and body id."""

    repeat_id: str
    iteration: int
    body_id: str

    @property
    def draw_as(self) -> tuple[str, int]:
        """The template id and round the copy's keyed seed draws under.

        A copy draws as its body entry in its own iteration, so the iterations
        of one repeat draw apart. A dynamic plan never holds a repeat, so the
        workflow's round stands and the iteration is the copy's round.
        """
        return self.body_id, self.iteration


class _Repeat(NamedTuple):
    """One declared repeat, keyed on the typed entry it unrolls."""

    entry: RepeatOp

    @property
    def id(self) -> str:
        return self.entry.id

    @property
    def body_ids(self) -> list[str]:
        return self.entry.body_ids

    @property
    def written_ids(self) -> list[str]:
        """Every name one iteration registers: each body id and its router branches."""
        names: list[str] = []
        for body in self.entry.body:
            names.append(body.id)
            if isinstance(body, RouterOp):
                names.extend(f"{body.id}.{branch}" for branch in body.branches)
        return names

    def routed(self) -> dict[str, tuple[str, ...]]:
        """Each body router's branches, keyed by its body id."""
        return {
            body.id: body.branches
            for body in self.entry.body
            if isinstance(body, RouterOp)
        }

    def at(self, index: int, body_id: str) -> str:
        return f"{self.id}.{index}.{body_id}"

    def names(self, index: int, source: str) -> dict[str, str]:
        """The names iteration ``index`` writes, ``$in`` included."""
        read = source if index == 1 else self.at(index - 1, self.entry.output)
        return {
            INPUT_REF: read,
            **{name: self.at(index, name) for name in self.written_ids},
        }


class Unrolled(NamedTuple):
    """The unrolled ops, their binder, each copy's seed identity and body routers.

    ``copied_routers`` holds the ids of the routers a repeat copied, which
    carry a dotted id.
    """

    ops: list[DocumentOp]
    bind: References
    copies: dict[str, CopyIdentity]
    copied_routers: frozenset[str]


def unroll_repeats(ops: Sequence[DocumentOp], known_ids: set[str]) -> Unrolled:
    """Replace every ``RepeatOp`` entry with its unrolled iterations.

    ``known_ids`` holds the workflow input names, which a repeat's ``input``
    may name. Repeats are unrolled in dependency order. The returned binder
    takes a parser id map to one referring op. Each copy keeps the seed
    identity of the body entry and the one-based iteration it runs as.
    """
    plain = {entry.id for entry in ops if not isinstance(entry, RepeatOp)}
    repeats: dict[str, _Repeat] = {}
    for entry in ops:
        if not isinstance(entry, RepeatOp):
            continue
        spec = _Repeat(entry)
        if spec.id in repeats or spec.id in known_ids or spec.id in plain:
            raise ValueError(f"duplicate id '{spec.id}'")
        repeats[spec.id] = spec
    if repeats:
        plain |= _router_branch_ids(ops)

    owner: dict[str, str] = {}
    for spec in repeats.values():
        for body_id in spec.written_ids:
            if body_id in owner or body_id in plain:
                raise ValueError(
                    f"RepeatOp '{spec.id}' body id '{body_id}' collides with an id "
                    "outside the repeat"
                )
            owner[body_id] = spec.id
        _check_output(spec)
        for child in _children(spec.entry):
            _check_output(_Repeat(child))
        if spec.entry.input not in known_ids | plain | (set(repeats) - {spec.id}):
            raise ValueError(
                f"RepeatOp '{spec.id}' input '{spec.entry.input}' is unknown"
            )

    ordered = _in_dependency_order(repeats)
    outside: dict[str, str] = {}
    sources: dict[str, str] = {}
    for spec in ordered:
        if spec.entry.input == INPUT_REF:
            raise ValueError(f"RepeatOp '{spec.id}' input '{INPUT_REF}' is unknown")
        sources[spec.id] = outside.get(spec.entry.input, spec.entry.input)
        outside[spec.id] = _output_id(spec.entry, "", spec.entry.times)

    frames: dict[str, dict[str, str]] = {}
    frame_owner: dict[str, str] = {}
    iterations: dict[str, list[DocumentOp]] = {}
    copies: dict[str, CopyIdentity] = {}
    copied_routers: set[str] = set()
    total = 0

    def expand(
        entry: RepeatOp, source: str, outer: dict[str, str], prefix: str
    ) -> list[DocumentOp]:
        nonlocal total
        spec = _Repeat(entry.model_copy(update={"id": f"{prefix}{entry.id}"}))
        made: list[DocumentOp] = []
        last = source
        for index in range(1, entry.times + 1):
            iteration = {**spec.names(index, source), INPUT_REF: last}
            here = f"{spec.id}.{index}."
            frame = {**outside, **outer, **iteration}
            for child in _children(entry):
                ids = _Repeat(child).written_ids
                if len(set(ids)) != len(ids) or any(
                    one in frame or one in plain or one in known_ids for one in ids
                ):
                    raise ValueError(
                        f"RepeatOp '{child.id}' body id collides with an id"
                    )
                frame[child.id] = _output_id(child, here, child.times)
            last = frame[entry.output]
            for body in entry.body:
                if isinstance(body, RepeatOp):
                    if body.input in {entry.id, body.id} or body.input not in (
                        frame.keys() | plain | known_ids
                    ):
                        raise ValueError(
                            f"RepeatOp '{body.id}' input '{body.input}' is unknown"
                        )
                    made.extend(
                        expand(body, frame.get(body.input, body.input), frame, here)
                    )
                    continue
                total += 1
                if total > MAX_UNROLLED:
                    raise ValueError(
                        f"RepeatOp '{spec.id}' would unroll {total} entries, over the"
                        f" limit of {MAX_UNROLLED}"
                    )
                new_id = iteration[body.id]
                template = body.id if not prefix else f"{here}{body.id}"
                copy = _iteration_copy(body, new_id, index, template)
                frames[new_id] = frame
                frame_owner[new_id] = entry.id
                copies[copy.id] = CopyIdentity(spec.id, index, template)
                if isinstance(body, RouterOp):
                    copied_routers.add(copy.id)
                    for branch in body.branches:
                        frames[f"{new_id}.{branch}"] = frame
                        frame_owner[f"{new_id}.{branch}"] = entry.id
                made.append(copy)
        return made

    for spec in ordered:
        iterations[spec.id] = expand(spec.entry, sources[spec.id], {}, "")

    unrolled: list[DocumentOp] = []
    for entry in ops:
        if isinstance(entry, RepeatOp):
            unrolled.extend(iterations[entry.id])
        else:
            unrolled.append(entry)

    def bind(ids: Mapping[str, str], where: str, referrer: str) -> Scoped:
        return Scoped(
            ids,
            where,
            owner,
            frames.get(referrer, outside),
            frame_owner.get(referrer),
        )

    return Unrolled(unrolled, bind, copies, frozenset(copied_routers))


def _children(entry: RepeatOp) -> list[RepeatOp]:
    """Every repeat nested anywhere in ``entry``'s body."""
    direct = [body for body in entry.body if isinstance(body, RepeatOp)]
    return [child for one in direct for child in (one, *_children(one))]


def _output_id(entry: RepeatOp, prefix: str, run: int) -> str:
    """The generated id of a repeat's output in run ``run``, following nesting."""
    inner = next(item for item in entry.body if item.id == entry.output)
    here = f"{prefix}{entry.id}.{run}."
    if isinstance(inner, RepeatOp):
        return _output_id(inner, here, inner.times)
    return f"{here}{inner.id}"


def _router_branch_ids(ops: Sequence[DocumentOp]) -> set[str]:
    """The branch ids the routers outside any repeat register, ``<id>.<branch>``."""
    return {
        f"{entry.id}.{branch}"
        for entry in ops
        if isinstance(entry, RouterOp)
        for branch in entry.branches
    }


def _check_output(spec: _Repeat) -> None:
    """A repeat's ``output`` is a body id that is not a body router."""
    routed = spec.routed()
    if spec.entry.output in routed:
        branches = ", ".join(
            f"'{spec.entry.output}.{branch}'" for branch in routed[spec.entry.output]
        )
        raise ValueError(
            f"RepeatOp '{spec.id}' output '{spec.entry.output}' is a body router; name"
            f" its branch, one of {branches}"
        )
    if spec.entry.output not in spec.body_ids:
        raise ValueError(
            f"RepeatOp '{spec.id}' output '{spec.entry.output}' is not one of its "
            f"body ids {sorted(spec.body_ids)}"
        )


def _iteration_copy(
    body: DocumentOp, new_id: str, index: int, template: str
) -> DocumentOp:
    """``body`` as iteration ``index`` runs it, its literal seed redrawn."""
    copy = body.model_copy(update={"id": new_id})
    seed = _literal_seed(body)
    if seed is None or not isinstance(copy, _SEEDED_DOCS):
        return copy
    drawn = keyed_seed(seed, template, index, "")
    config = copy.config.model_copy(update={"seed": drawn})
    return copy.model_copy(update={"config": config})


def _literal_seed(body: DocumentOp) -> int | None:
    """The literal seed ``body``'s ``config`` carries, or None when it has none."""
    if not isinstance(body, _SEEDED_DOCS):
        return None
    return body.config.seed


def _in_dependency_order(repeats: dict[str, _Repeat]) -> list[_Repeat]:
    """``repeats`` in unroll order: a repeat's source repeat comes first."""
    ordered: list[_Repeat] = []
    pending = repeats.copy()
    while pending:
        ready = [spec for spec in pending.values() if spec.entry.input not in pending]
        if not ready:
            named = ", ".join(f"'{rid}'" for rid in sorted(pending))
            raise ValueError(f"cycle detected between repeats {named}")
        ordered.extend(ready)
        pending = {rid: spec for rid, spec in pending.items() if spec not in ready}
    return ordered
