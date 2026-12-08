"""The ``RepeatOp`` YAML construct: a fixed-count repeat of a typed op body.

:func:`unroll_repeats` rewrites each repeat entry into ordinary op entries of
the same union before any id is registered, so one declared op exists per
iteration.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from .constructs import INPUT_REF, MAX_UNROLLED, DocumentOp, RepeatOp

__all__ = [
    "INPUT_REF",
    "References",
    "Unrolled",
    "unroll_repeats",
]


class _Scoped(Mapping[str, str]):
    """A parser id map with one op's scoped names in front of it: a lookup
    that is out of place at the referring op raises."""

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


References = Callable[[Mapping[str, str], str, str], _Scoped]


class _Repeat(NamedTuple):
    """One declared repeat, keyed on the typed entry it unrolls."""

    entry: RepeatOp

    @property
    def id(self) -> str:
        return self.entry.id

    @property
    def body_ids(self) -> list[str]:
        return self.entry.body_ids

    def at(self, index: int, body_id: str) -> str:
        return f"{self.id}.{index}.{body_id}"

    def names(self, index: int, source: str) -> dict[str, str]:
        """The names iteration ``index`` writes, ``$in`` included."""
        read = source if index == 1 else self.at(index - 1, self.entry.output)
        return {INPUT_REF: read, **{bid: self.at(index, bid) for bid in self.body_ids}}


class Unrolled(NamedTuple):
    """The unrolled ops and the binder a referring op takes its ids through."""

    ops: list[DocumentOp]
    bind: References


def unroll_repeats(ops: Sequence[DocumentOp], known_ids: set[str]) -> Unrolled:
    """Replace every ``RepeatOp`` entry with its unrolled iterations.

    ``known_ids`` holds the workflow input names, which a repeat's ``input``
    may name. Repeats are unrolled in dependency order. The returned binder
    takes a parser id map to one referring op.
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

    owner: dict[str, str] = {}
    for spec in repeats.values():
        for body_id in spec.body_ids:
            if body_id in owner or body_id in plain:
                raise ValueError(
                    f"RepeatOp '{spec.id}' body id '{body_id}' collides with an id "
                    "outside the repeat"
                )
            owner[body_id] = spec.id
        if spec.entry.output not in spec.body_ids:
            raise ValueError(
                f"RepeatOp '{spec.id}' output '{spec.entry.output}' is not one of its "
                f"body ids {sorted(spec.body_ids)}"
            )
        if spec.entry.input not in known_ids | plain | (set(repeats) - {spec.id}):
            raise ValueError(
                f"RepeatOp '{spec.id}' input '{spec.entry.input}' is unknown"
            )

    ordered = _in_dependency_order(repeats)
    outside: dict[str, str] = {}
    sources: dict[str, str] = {}
    total = 0
    for spec in ordered:
        sources[spec.id] = outside.get(spec.entry.input, spec.entry.input)
        outside[spec.id] = spec.at(spec.entry.times, spec.entry.output)
        total += spec.entry.times * len(spec.entry.body)
        if total > MAX_UNROLLED:
            raise ValueError(
                f"RepeatOp '{spec.id}' would unroll {total} entries, "
                f"over the limit of {MAX_UNROLLED}"
            )

    frames: dict[str, dict[str, str]] = {}
    frame_owner: dict[str, str] = {}
    iterations: dict[str, list[DocumentOp]] = {}
    for spec in ordered:
        iterations[spec.id] = []
        for index in range(1, spec.entry.times + 1):
            iteration = spec.names(index, sources[spec.id])
            frames.update(
                (spec.at(index, body_id), {**outside, **iteration})
                for body_id in spec.body_ids
            )
            frame_owner.update(
                (spec.at(index, body_id), spec.id) for body_id in spec.body_ids
            )
            iterations[spec.id].extend(
                body_copy.model_copy(update={"id": iteration[body_copy.id]})
                for body_copy in spec.entry.body
            )

    unrolled: list[DocumentOp] = []
    for entry in ops:
        if isinstance(entry, RepeatOp):
            unrolled.extend(iterations[entry.id])
        else:
            unrolled.append(entry)

    def bind(ids: Mapping[str, str], where: str, referrer: str) -> _Scoped:
        return _Scoped(
            ids,
            where,
            owner,
            frames.get(referrer, outside),
            frame_owner.get(referrer),
        )

    return Unrolled(unrolled, bind)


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
