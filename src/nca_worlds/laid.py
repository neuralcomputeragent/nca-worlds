"""Questions laid out as statements of things, and what a statement leaves of the arrangements.

A statement is of one thing or two in a frame, or counts, or joins two. A question laid out is its lines
that are statements, the sentence asking, and each answer with the statement it is. In a layout, a statement
holds in some of the arrangements under a meaning for each of its frames; where the arrangements are too
many to build, what the lines leave is found by narrowing (``narrow``) and shown by a few arrangements.
Nothing here knows what any word says.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from copy import copy
from functools import cache
from typing import NamedTuple

import numpy as np

from .layouts import APART, Layout
from .narrow import Narrowing, Test
from .whole import Key

Said = tuple[tuple[str, ...], str]


class Count(NamedTuple):
    """A statement that counts: the words that count, the things counted among, and the frame of one thing."""

    around: str
    things: tuple[str, ...]
    frame: str


class Join(NamedTuple):
    """A statement that joins two: the words around them, and the two, each of one thing or two."""

    around: str
    first: Said
    second: Said


Statement = Said | Count | Join
COUNTS: tuple[Hashable, ...] = tuple((how, count) for how in ("exactly", "most", "least") for count in range(4))
JOINS: tuple[Hashable, ...] = tuple(range(1, 15))


def keys(statement: Statement) -> list[Key]:
    """What must be given a meaning for a statement to say anything: its frame, by how many things it shows;
    the words that count and the frame counted; the words that join and the frames joined."""
    if isinstance(statement, Count):
        return [("count", statement.around), (1, statement.frame)]
    if isinstance(statement, Join):
        return [("join", statement.around), *keys(statement.first), *keys(statement.second)]
    return [(len(statement[0]), statement[1])]


class Laid(NamedTuple):
    """A question whose answers are statements of their own things: its lines that are statements; the frame
    of the sentence asking; each answer offered with the statement it is; and every thing the question shows
    anywhere, which are the things there are to place."""

    lines: tuple[Statement, ...]
    asked: str
    options: tuple[tuple[str, Statement | None], ...]
    things: tuple[str, ...]


def _bits(held: np.ndarray) -> int:
    return int.from_bytes(np.packbits(held).tobytes(), "big")


def simple(frames: Iterable[str]) -> frozenset[str]:
    """Of some frames of one or two things, those that are not another of them with words that count, or two
    others with words that join."""
    known: set[str] = set()
    for frame in sorted(set(frames), key=lambda frame: (len(frame.split()), frame)):
        if 1 <= frame.split().count("_") <= 2 and frame.replace("_", "").strip() and _parted(frame.split(), frozenset(known)) is None:
            known.add(frame)
    return frozenset(known)


@cache
def _sizes(known: frozenset[str]) -> tuple[int, ...]:
    return tuple(sorted({len(frame.split()) for frame in known}))


def _parted(said: list[str], known: frozenset[str]) -> tuple[str, str, str, int] | tuple[str, str, int] | None:
    """A frame as two known frames and the words around them (those words, the two, and how many places the
    first has), or as a known frame of one thing whose place is several in a row and the words around it
    (those words, the frame, and where the row starts); ``None`` where it is neither."""
    size, sizes = len(said), _sizes(known)
    for start in range(size):
        for end in (start + long for long in sizes if start + long <= size):
            first = " ".join(said[start:end])
            if first not in known:
                continue
            for begin in range(end, size):
                for stop in (begin + long for long in sizes if begin + long <= size):
                    second = " ".join(said[begin:stop])
                    rest = [*said[:start], "_", *said[end:begin], "_", *said[stop:]]
                    if second in known and "_" not in said[:start] + said[end:begin] + said[stop:] and len(rest) > 2:
                        return " ".join(rest), first, second, first.split().count("_")
    for start in range(size):
        run = next((at for at in range(start, size) if said[at] != "_"), size) - start
        if run >= 2 and (start == 0 or said[start - 1] != "_"):
            once = [*said[:start], "_", *said[start + run:]]
            for begin in range(len(once)):
                for stop in (begin + long for long in sizes if begin + long <= len(once)):
                    inner, rest = " ".join(once[begin:stop]), [*once[:begin], *once[stop:]]
                    if inner in known and begin <= start < stop and rest and "_" not in rest:
                        return " ".join(rest), inner, start
    return None


def stated(things: tuple[str, ...], frame: str, known: frozenset[str]) -> Statement | None:
    """A sentence, as its things and its frame, as a statement: of one or two things in a known frame; one
    that counts; one that joins two; or ``None``."""
    if frame in known:
        return things, frame
    found = _parted(frame.split(), known)
    if found is None:
        return None
    if len(found) == 3:
        return Count(found[0], things, found[1])
    around, first, second, count = found
    return Join(around, (things[:count], first), (things[count:], second))


def laid(question: tuple[Sequence[str], str, Sequence[str]], split: Callable[[str], Said], known: frozenset[str]) -> Laid | None:
    """A question as lines and answers that are statements, or ``None`` where no answer offered is a
    statement of things other than the two the sentence asking shows, or some answer is no statement at all:
    an answer not read might be the one that must hold, or could. ``known`` are the frames of one or two
    things that are statements by themselves (``simple``); any other line or answer is a statement where it
    counts or joins in those frames (``stated``); a line that is none is left out."""
    asked, frame = split(question[1])
    pair = {asked[0], asked[-1]} if asked else set()
    answers = [(option, *split(option)) for option in question[2]]
    if not any(things and words.replace("_", "").strip() and set(things) != pair for _, things, words in answers):
        return None
    read = [split(line) for line in question[0]]
    lines = tuple(one for one in (stated(things, words, known) for things, words in read) if one is not None)
    shown = {thing for things, _ in read for thing in things} | set(asked) | {thing for _, things, _ in answers for thing in things}
    options = tuple((option, stated(things, words, known)) for option, things, words in answers)
    return None if any(statement is None for _, statement in options) else Laid(lines, frame, options, tuple(sorted(shown)))


_SHAPED: dict[tuple[Hashable, ...], tuple[np.ndarray | None, dict[tuple[Hashable, ...], int]]] = {}


def _shaped(layout: Layout, size: int, lengths: tuple[int, ...]) -> tuple[np.ndarray | None, dict[tuple[Hashable, ...], int]]:
    """The arrangements of so many things with classes of these lengths set apart, the classes' things
    first and in turn, and what was worked out over them: one table for every question of that shape,
    whichever of its things the classes are."""
    key = (layout.name, layout.parted, size, lengths)
    if key not in _SHAPED:
        assert layout.parted is not None
        starts = [sum(lengths[:at]) for at in range(len(lengths))]
        _SHAPED[key] = (layout.parted(size, [list(range(start, start + length)) for start, length in zip(starts, lengths, strict=True)]), {})
    return _SHAPED[key]


class _Seen:
    """One question in one layout: its things, the arrangements, and which of them each statement holds in."""

    def __init__(self, case: Laid, layout: Layout, apart: frozenset[Key] = frozenset()) -> None:
        self.said = [*case.lines, *(statement for _, statement in case.options if statement is not None)]
        self._shared: dict[tuple[Hashable, ...], int] | None = None
        self.where = {thing: n for n, thing in enumerate(case.things)}
        self.size, self.layout, self.models = len(case.things), layout, layout.models(len(case.things))
        if self.models is None and apart and layout.parted is not None:
            classes = [sorted({self.where[other[0][0]] for other in self.said
                               if not isinstance(other, Count | Join) and (1, other[1]) == key and len(other[0]) == 1}) for key in sorted(apart)]
            classes = [one for one in classes if one]
            order = [thing for one in classes for thing in one]
            if len(set(order)) < len(order):
                self.models = layout.parted(self.size, classes)
            else:
                order += [thing for thing in range(self.size) if thing not in set(order)]
                self.models, shared = _shaped(layout, self.size, tuple(len(one) for one in classes))
                if self.models is not None:
                    column = {thing: at for at, thing in enumerate(order)}
                    self.where, self._shared = {thing: column[n] for thing, n in self.where.items()}, shared
        self.one = layout.one(self.size)
        self.keys = sorted({key for statement in self.said for key in keys(statement)}, key=repr)
        self.full = 0 if self.models is None else _bits(np.ones(len(self.models), dtype=bool))
        self._known: dict[tuple[Statement, tuple[Hashable, ...]], int] = {}
        self.narrow = self.models is None and layout.places > 0
        self._shown: dict[tuple[Hashable, ...], tuple[int, dict[str, int]] | None] = {}
        self._tests: dict[tuple[Statement, tuple[Hashable, ...]], list[Test]] = {}
        self._pairs: dict[tuple[int, int], Test] = {}
        self._cut: tuple[int, _Seen] | None = None
        self._quick: dict[Statement, tuple[tuple[int, ...], dict[tuple[Hashable, ...], int], Statement]] = {}
        self._tried: dict[tuple[Hashable, ...], int] = {}
        self._narrowing = Narrowing(self.size, max(layout.places, 1))

    def array(self, statement: Statement, meant: dict[Key, Hashable], rows: np.ndarray | None = None) -> np.ndarray:
        """In which arrangements a statement holds, under a meaning for each of its keys: of the layout's
        own, or of the rows given."""
        rows = self.models if rows is None else rows
        assert rows is not None
        if isinstance(statement, Count):
            total = sum(self.array(((thing,), statement.frame), meant, rows).astype(int) for thing in statement.things)
            how, count = meant["count", statement.around]  # type: ignore[misc]
            return total == count if how == "exactly" else total <= count if how == "most" else total >= count
        if isinstance(statement, Join):
            first, second, way = self.array(statement.first, meant, rows), self.array(statement.second, meant, rows), meant["join", statement.around]
            out = np.zeros(len(rows), dtype=bool)
            for bit in range(4):
                if way >> bit & 1:  # type: ignore[operator]
                    out |= (first if bit & 1 else ~first) & (second if bit & 2 else ~second)
            return out
        found, frame = statement
        meaning = meant[len(found), frame]
        first = rows[:, self.where[found[0]]]
        if meaning == APART and len(found) == 1:
            return np.all([first != rows[:, self.where[thing]] for thing in self.alike(frame) - {found[0]}] or [np.ones(len(first), dtype=bool)], axis=0)
        return self.one[meaning](first) if len(found) == 1 else self.layout.two[meaning](first, rows[:, self.where[found[1]]])

    def alike(self, frame: str) -> set[str]:
        """The things the question says a frame of one thing of."""
        return {other[0][0] for other in self.said if not isinstance(other, Count | Join) and other[1] == frame and len(other[0]) == 1}

    def reads(self, statement: Statement, meant: dict[Key, Hashable]) -> set[int]:
        """The things whose places a statement depends on, under a meaning for each of its keys."""
        if isinstance(statement, Count):
            return set().union(*(self.reads(((thing,), statement.frame), meant) for thing in statement.things))
        if isinstance(statement, Join):
            return self.reads(statement.first, meant) | self.reads(statement.second, meant)
        found, frame = statement
        apart = len(found) == 1 and meant[1, frame] == APART
        return {self.where[thing] for thing in (self.alike(frame) | set(found) if apart else found)}

    def tests(self, statement: Statement, meant: dict[Key, Hashable]) -> list[Test]:
        """A statement as tests for narrowing, kept from one reading to the next. One that sets a thing
        apart is a test with each of the other things it is set apart from."""
        key = (statement, tuple(meant[one] for one in keys(statement)))
        if key not in self._tests:
            if not isinstance(statement, Count | Join) and len(statement[0]) == 1 and meant[1, statement[1]] == APART:
                mine = self.where[statement[0][0]]
                others = sorted(self.where[thing] for thing in self.alike(statement[1]) - {statement[0][0]})
                self._tests[key] = [self._pair(*sorted((mine, other))) for other in others]
            else:
                self._tests[key] = [(tuple(sorted(self.reads(statement, meant))), lambda rows: self.array(statement, meant, rows))]
        return self._tests[key]

    def _pair(self, first: int, second: int) -> Test:
        """Two things in places that differ; one test for a pair, whichever of the two it is said of."""
        if (first, second) not in self._pairs:
            self._pairs[first, second] = ((first, second), lambda rows: rows[:, first] != rows[:, second])
        return self._pairs[first, second]

    def shown(self, case: Laid, meant: dict[Key, Hashable], tries: int = 40) -> tuple[int, dict[str, int]] | None:
        """Where the arrangements are not built: a few arrangements the lines leave, found by narrowing
        (``Narrowing.witnesses``), as all their bits, and for each answer that is a statement those of them
        it holds in. What must hold of the arrangements left holds of these and what could does, as for all
        of them. ``None`` where narrowing did not settle it within so many tries."""
        key = tuple(meant[one] for one in self.keys)
        if key not in self._shown or (self._shown[key] is None and self._tried.get(key, 0) < tries):
            self._tried[key] = tries
            meant = dict(meant)
            asked = [(option, statement) for option, statement in case.options if statement is not None]
            asks: list[Test] = [(tuple(sorted(self.reads(statement, meant))), lambda rows, statement=statement: self.array(statement, meant, rows))  # type: ignore[misc]
                                for _, statement in asked]
            rows = self._narrowing.witnesses(list(dict.fromkeys(test for line in case.lines for test in self.tests(line, meant))), asks, tries)
            self._shown[key] = None if rows is None else (
                _bits(np.ones(len(rows), dtype=bool)) if len(rows) else 0,
                {option: _bits(self.array(statement, meant, rows)) if len(rows) else 0 for option, statement in asked})
        return self._shown[key]

    def quick(self, statement: Statement) -> tuple[tuple[int, ...], dict[tuple[Hashable, ...], int], Statement]:
        """For going through many readings: where a statement's keys stand among the question's, and the
        arrangements it holds in by the meanings at those places alone, filled as they are met."""
        if statement not in self._quick:
            self._quick[statement] = (tuple(self.keys.index(key) for key in keys(statement)), {}, statement)
        return self._quick[statement]

    def cut(self, left: int) -> _Seen:
        """The same question over the arrangements ``left`` alone, numbered anew; the last one asked for is kept."""
        if self._cut is None or self._cut[0] != left:
            assert self.models is not None
            held = np.unpackbits(np.frombuffer(left.to_bytes((len(self.models) + 7) // 8, "big"), dtype=np.uint8))[:len(self.models)].astype(bool)
            less = copy(self)
            less.models = self.models[held]
            less.full = _bits(np.ones(len(less.models), dtype=bool))
            less._known, less._quick, less._cut, less._shared = {}, {}, None, None
            self._cut = (left, less)
        return self._cut[1]

    def holds(self, statement: Statement, meant: dict[Key, Hashable]) -> int:
        """The arrangements a statement holds in, as bits."""
        key = (statement, tuple(meant[one] for one in keys(statement)))
        if key not in self._known:
            shape: tuple[Hashable, ...] | None = None
            if self._shared is not None and not isinstance(statement, Count | Join):
                apart = sorted(self.where[thing] for thing in self.alike(statement[1])) if len(statement[0]) == 1 and key[1][0] == APART else ()
                shape = (key[1][0], *(self.where[thing] for thing in statement[0]), *apart)
            if shape is None or self._shared is None:
                self._known[key] = _bits(self.array(statement, meant))
            else:
                if shape not in self._shared:
                    self._shared[shape] = _bits(self.array(statement, meant))
                self._known[key] = self._shared[shape]
        return self._known[key]
