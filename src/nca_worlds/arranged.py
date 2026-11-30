"""Things laid out in places, with every arrangement tried.

A layout says how things may be placed: in a row, each thing in a place of its own, or in a few groups, any number
to a group. A statement is of two things (one before the other, next to it, in the same group) or of one thing (it
is in this place, in that group); what a frame means is one such relation of places, and which one is not
written anywhere: the reasoner learns it from answers. A statement may also count (of how many of some things a
statement of one thing holds: exactly, at most or at least so many) or join two statements (in one of the ways
two statements can be true or not together); what the words that count or join mean is learned likewise. Under a reading, the lines of a question leave some of the
arrangements, and an answer that is itself a statement holds in all of them, in some, or in none. Whether a
question wants the answer that must hold or one that could is learned as well. Before any answer, a meaning
under which a frame's own lines, in the questions read, leave no arrangement is dropped; and a meaning that is in
no reading explaining an answered question, one under which the right answer alone must hold, or alone could,
is dropped as well, question after question until nothing changes.

Arrangements are kept as the bits of one whole number, so that what several statements leave together is one
``and``. Nothing here knows what any word says.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from functools import cache
from itertools import permutations, product
from math import prod, sqrt
from typing import NamedTuple

import numpy as np

from nca.learning.signs import Way

Places = Callable[[np.ndarray, np.ndarray], np.ndarray]
Place = Callable[[np.ndarray], np.ndarray]
Said = tuple[tuple[str, ...], str]
Key = tuple[Hashable, str]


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


class Layout(NamedTuple):
    """A way of placing things: its name, the arrangements of so many things (a row for each arrangement, a
    thing's place in each column) or ``None`` where they are too many, what a frame of two things may mean,
    what a frame of one thing may mean among so many things, and, for a meaning among so many things, the
    meanings it becomes when the places are renamed in a way that leaves the layout as it was (a row read
    from the other end, the groups called by each other's names). Last, where a list of things can show an
    arrangement, the places it shows: given the list and every thing there is, a place for each thing
    placed, or ``None`` where this list shows none."""

    name: str
    models: Callable[[int], np.ndarray | None]
    two: dict[Hashable, Places]
    one: Callable[[int], dict[Hashable, Place]]
    renamed: Callable[[Hashable, int], Sequence[Hashable]]
    listed: Callable[[Sequence[str], Sequence[str]], dict[str, int] | None] | None = None


@cache
def _orders(size: int) -> np.ndarray:
    return np.array(list(permutations(range(size))), dtype=np.int8)


@cache
def _sorted(size: int, groups: int) -> np.ndarray:
    return np.array(list(product(range(groups), repeat=size)), dtype=np.int8)


def _at(place: int, said: bool, end: bool, size: int) -> Place:
    at = size - 1 - place if end else place
    return lambda a: (a == at) == said


def row(most: int = 8) -> Layout:
    """Places in a row, one thing in each. Two things: one before the other, or just before it, or beside it,
    each said or denied. One thing: its place, counted from the start in the first half of the row and from
    the end in the second, said or denied. A list of things, none twice, shows them in a row in its order."""
    two: dict[Hashable, Places] = {
        "before": lambda a, b: a < b, "after": lambda a, b: a > b,
        "next": lambda a, b: b - a == 1, "not next": lambda a, b: b - a != 1,
        "prior": lambda a, b: a - b == 1, "not prior": lambda a, b: a - b != 1,
        "beside": lambda a, b: abs(a - b) == 1, "not beside": lambda a, b: abs(a - b) != 1,
    }
    other = {"before": "after", "next": "prior", "not next": "not prior", "at": "end", "not at": "not end"}
    other |= {back: forth for forth, back in other.items()}

    def one(size: int) -> dict[Hashable, Place]:
        out: dict[Hashable, Place] = {}
        for said in (True, False):
            for place in range((size + 1) // 2):
                out["at" if said else "not at", place] = _at(place, said, False, size)
            for place in range(size // 2):
                out["end" if said else "not end", place] = _at(place, said, True, size)
        return out

    def renamed(meaning: Hashable, size: int) -> Sequence[Hashable]:
        if isinstance(meaning, tuple):
            return () if size % 2 and meaning[1] == size // 2 else ((other[meaning[0]], meaning[1]),)
        return (other[meaning],) if meaning in other else ()

    def listed(found: Sequence[str], things: Sequence[str]) -> dict[str, int] | None:
        return {thing: at for at, thing in enumerate(found)} if len(set(found)) == len(found) else None

    return Layout("row", lambda size: _orders(size) if size <= most else None, two, one, renamed, listed)


def groups(count: int, most: int = 9) -> Layout:
    """So many groups, any number of things in each. Two things: in the same group or not. One thing: in this
    group, or, where there are more than two groups, not in it."""
    def one(size: int) -> dict[Hashable, Place]:
        out: dict[Hashable, Place] = {}
        for group in range(count):
            out["in", group] = lambda a, group=group: a == group
            if count > 2:
                out["not in", group] = lambda a, group=group: a != group
        return out

    def renamed(meaning: Hashable, size: int) -> Sequence[Hashable]:
        return [(meaning[0], group) for group in range(count) if group != meaning[1]] if isinstance(meaning, tuple) else ()

    return Layout(f"groups{count}", lambda size: _sorted(size, count) if count ** size <= 3 ** most else None,
                  {"same": lambda a, b: a == b, "other": lambda a, b: a != b}, one, renamed)


def chosen() -> Layout:
    """Things chosen or left out, as a list of some of them shows: no arrangement is tried. Two things: each
    way their being chosen can be true or not together, but for all and none, numbered as the joinings are.
    One thing: chosen, or left out."""
    def both(way: int) -> Places:
        return lambda a, b: bool(way >> (int(a == 0) | int(b == 0) << 1) & 1)  # type: ignore[return-value]

    def listed(found: Sequence[str], things: Sequence[str]) -> dict[str, int] | None:
        return {thing: int(thing not in found) for thing in things}

    return Layout("chosen", lambda size: None, {way: both(way) for way in range(1, 15)},
                  lambda size: {("in", 0): lambda a: a == 0, ("in", 1): lambda a: a == 1}, lambda meaning, size: (), listed)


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


class _Seen:
    """One question in one layout: its things, the arrangements, and which of them each statement holds in."""

    def __init__(self, case: Laid, layout: Layout) -> None:
        self.said = [*case.lines, *(statement for _, statement in case.options if statement is not None)]
        self.where = {thing: n for n, thing in enumerate(case.things)}
        self.size, self.layout, self.models = len(case.things), layout, layout.models(len(case.things))
        self.one = layout.one(self.size)
        self.keys = sorted({key for statement in self.said for key in keys(statement)}, key=repr)
        self.full = 0 if self.models is None else _bits(np.ones(len(self.models), dtype=bool))
        self._known: dict[tuple[Statement, tuple[Hashable, ...]], int] = {}

    def array(self, statement: Statement, meant: dict[Key, Hashable]) -> np.ndarray:
        """In which arrangements a statement holds, under a meaning for each of its keys."""
        assert self.models is not None
        if isinstance(statement, Count):
            total = sum(self.array(((thing,), statement.frame), meant).astype(int) for thing in statement.things)
            how, count = meant["count", statement.around]  # type: ignore[misc]
            return total == count if how == "exactly" else total <= count if how == "most" else total >= count
        if isinstance(statement, Join):
            first, second, way = self.array(statement.first, meant), self.array(statement.second, meant), meant["join", statement.around]
            out = np.zeros(len(self.models), dtype=bool)
            for bit in range(4):
                if way >> bit & 1:  # type: ignore[operator]
                    out |= (first if bit & 1 else ~first) & (second if bit & 2 else ~second)
            return out
        found, frame = statement
        meaning = meant[len(found), frame]
        first = self.models[:, self.where[found[0]]].astype(int)
        return self.one[meaning](first) if len(found) == 1 else self.layout.two[meaning](first, self.models[:, self.where[found[1]]].astype(int))

    def holds(self, statement: Statement, meant: dict[Key, Hashable]) -> int:
        """The arrangements a statement holds in, as bits."""
        key = (statement, tuple(meant[one] for one in keys(statement)))
        if key not in self._known:
            self._known[key] = _bits(self.array(statement, meant))
        return self._known[key]


Fit = tuple[str, bool]
FITS: tuple[Fit, ...] = (("must", True), ("must", False), ("could", True), ("could", False))


def _band(least: int, met: int) -> float:
    """Two standard errors of a count of ``least`` in ``met``."""
    return 2 * sqrt(least * (1 - least / max(met, 1)))


class Arranger:
    """Gives the ways of answering questions laid out, from the layouts, the questions read and the answers."""

    def __init__(self, layouts: Sequence[Layout], most: int = 3000, looked: int = 60) -> None:
        self.layouts, self.most, self.looked = tuple(layouts), most, looked
        self.read: list[Laid] = []
        self.told: list[tuple[Laid, Hashable]] = []
        self._seen: dict[tuple[Laid, str], _Seen] = {}
        self._base: dict[tuple[str, Key, int], list[Hashable]] = {}
        self._first: dict[str, list[Key]] = {}
        self._alive: dict[str, tuple[dict[Key, set[Hashable]], dict[str, set[Fit]], dict[Key, tuple[int, int]]]] = {}
        self._able: dict[Key, set[str]] | None = None

    def take(self, cases: Iterable[Laid]) -> None:
        """The questions read, laid out; what they leave of each frame's meanings is worked out anew."""
        self.read = list(dict.fromkeys(cases))
        self._base.clear()
        self._first.clear()
        self._alive.clear()
        self._able = None

    def tell(self, told: Iterable[tuple[Laid, Hashable]]) -> None:
        """The questions answered so far, laid out, each with its answer."""
        self.told = list(told)
        self._alive.clear()
        self._able = None

    def seen(self, case: Laid, layout: Layout) -> _Seen:
        key = (case, layout.name)
        if key not in self._seen:
            self._seen[key] = _Seen(case, layout)
        return self._seen[key]

    def first(self, layout: Layout) -> list[Key]:
        """The frames by which a layout's places are told apart: those with a meaning that renaming the places
        changes, the one said in the most questions read first. A row read from the other end, or groups
        called by each other's names, answer every question alike, so one of each such family of readings is
        enough. It is picked by these frames' meanings: the first takes the first of a meaning and what it
        becomes under renaming, the next one of the first two, and so on, as groups are numbered in the order
        they are first met; every family of readings keeps one that way, and where the frames name places
        that differ, only one."""
        if layout.name not in self._first:
            said: dict[Key, int] = {}
            for case in self.read:
                for key in {key for line in case.lines for key in keys(line) if key[0] in (1, 2)}:
                    said[key] = said.get(key, 0) + 1
            size = max((len(case.things) for case in self.read), default=2)
            turning = [key for key in said if any(layout.renamed(meaning, size) for meaning in (layout.two if key[0] == 2 else layout.one(size)))]
            self._first[layout.name] = sorted(turning, key=lambda key: (said[key], key), reverse=True)
        return self._first[layout.name]

    def base(self, layout: Layout, key: Key, size: int) -> list[Hashable]:
        """The meanings a key may have, in a layout, among ``size`` things, before any answer. Words that
        count: exactly, at most or at least so many; words that join: each way two statements can be true or
        not together, but for all and none. A frame: those under which the frame's own lines in the questions
        read, at most ``looked`` of them, fail to leave any arrangement least often, within two standard
        errors of the least; for the frames the places are told apart by (``first``), of a meaning and what it
        becomes when the places are renamed, the first for the first frame, one of the first two for the next."""
        if key[0] in ("count", "join"):
            return list(COUNTS if key[0] == "count" else JOINS)
        at = (layout.name, key, size)
        if at not in self._base:
            every = list(layout.two if key[0] == 2 else layout.one(size))
            mine = [case for case in self.read if any(keys(line) == [key] for line in case.lines)][:self.looked]
            fails = dict.fromkeys(every, 0)
            for case in mine:
                seen = self.seen(case, layout)
                if seen.models is None:
                    continue
                lines = [line for line in case.lines if keys(line) == [key]]
                for meaning in every:
                    if key[0] == 1 and meaning not in seen.one:
                        continue
                    held = seen.full
                    for line in lines:
                        held &= seen.holds(line, {key: meaning})
                    fails[meaning] += not held
            least = min(fails.values(), default=0)
            kept = [meaning for meaning in every if fails[meaning] <= least + _band(least, len(mine))]
            if key in self.first(layout):
                rank = self.first(layout).index(key)
                kept = [meaning for meaning in kept if sum(repr(other) < repr(meaning) for other in layout.renamed(meaning, size)) <= rank]
            self._base[at] = kept
        return self._base[at]

    def readings(self, case: Laid, layout: Layout, choices: Sequence[Sequence[Hashable]]) -> Iterable[tuple[tuple[Hashable, ...], int, dict[str, int]]]:
        """Each reading of a question's keys from the meanings given: the meanings, the arrangements its lines
        leave, and for each answer that is a statement the arrangements it holds in. A reading under which
        the lines leave nothing comes with none left."""
        seen = self.seen(case, layout)
        for given in product(*choices):
            meant = dict(zip(seen.keys, given, strict=True))
            held = seen.full
            for statement in case.lines:
                held &= seen.holds(statement, meant)
                if not held:
                    break
            yield given, held, {} if not held else {option: seen.holds(statement, meant) for option, statement in case.options if statement is not None}

    @staticmethod
    def fits(held: int, told: dict[str, int]) -> dict[Fit, str]:
        """For "must" and "could" and for yes and no: the one answer of which that is so, where there is
        exactly one. "Must" is holding in every arrangement left, "could" in some."""
        out: dict[Fit, str] = {}
        for mode in ("must", "could"):
            values = {option: held & ~bits == 0 if mode == "must" else held & bits != 0 for option, bits in told.items()}
            for value in (True, False):
                mine = [option for option, one in values.items() if one == value]
                if len(mine) == 1:
                    out[mode, value] = mine[0]
        return out

    def alive(self, layout: Layout) -> tuple[dict[Key, set[Hashable]], dict[str, set[Fit]], dict[Key, tuple[int, int]]]:
        """What the answers so far leave, in a layout: for each frame its meanings, and for each sentence
        asking whether it wants what must hold, what need not, what could or what cannot. A reading explains
        an answered question when, under it and one of those four, the right answer is the one answer given.
        A meaning in no reading that explains a question is counted against there; the meanings counted
        against least often, within two standard errors, are kept; and so again until nothing changes. Last,
        for each frame, in how many of the answered questions with it nothing left explains the answer, and
        how many those questions are."""
        if layout.name not in self._alive:
            frames: dict[Key, set[Hashable]] = {}
            asks: dict[str, set[Fit]] = {}
            tables = []
            for case, answer in self.told:
                seen = self.seen(case, layout)
                choices = [self.base(layout, key, seen.size) for key in seen.keys]
                if seen.models is None or not seen.keys or prod(len(choice) for choice in choices) > self.most:
                    continue
                found = []
                for given, held, told in self.readings(case, layout, choices):
                    fits = frozenset(fit for fit, option in self.fits(held, told).items() if option == answer) if held else frozenset()
                    if fits:
                        found.append((given, fits))
                tables.append((seen.keys, [set(choice) for choice in choices], case.asked, found))
                for key, choice in zip(seen.keys, choices, strict=True):
                    frames.setdefault(key, set()).update(choice)
                asks.setdefault(case.asked, set(FITS))
            for _ in range(8):
                against: dict[Hashable, dict[Hashable, int]] = {key: dict.fromkeys(kept, 0) for key, kept in [*frames.items(), *asks.items()]}
                met: dict[Hashable, int] = dict.fromkeys(against, 0)
                for keys, choices, asked, found in tables:
                    live = [(given, fits & asks[asked]) for given, fits in found
                            if fits & asks[asked] and all(meaning in frames[key] for key, meaning in zip(keys, given, strict=True))]
                    for at, key in enumerate(keys):
                        met[key] += 1
                        backed = {given[at] for given, _ in live}
                        for meaning in frames[key] & choices[at]:
                            against[key][meaning] += meaning not in backed
                    met[asked] += 1
                    backed = {fit for _, fits in live for fit in fits}
                    for fit in asks[asked]:
                        against[asked][fit] += fit not in backed
                changed = False
                for key, counts in against.items():
                    least = min(counts.values(), default=0)
                    kept = {one for one, count in counts.items() if count <= least + _band(least, met[key])}
                    mine = frames if key in frames else asks
                    if kept != mine[key]:  # type: ignore[index]
                        mine[key], changed = kept, True  # type: ignore[index]
                if not changed:
                    break
            lost: dict[Key, tuple[int, int]] = {}
            for keys, _, asked, found in tables:
                dark = not any(fits & asks[asked] and all(meaning in frames[key] for key, meaning in zip(keys, given, strict=True)) for given, fits in found)
                for key in keys:
                    lost[key] = (lost.get(key, (0, 0))[0] + dark, lost.get(key, (0, 0))[1] + 1)
            self._alive[layout.name] = (frames, asks, lost)
        return self._alive[layout.name]

    def able(self) -> dict[Key, set[str]]:
        """For each frame of the answered questions, the layouts that leave unexplained the fewest of the
        questions with it, within two standard errors of the fewest."""
        if self._able is None:
            self._able = {}
            lost = {layout.name: self.alive(layout)[2] for layout in self.layouts}
            for key in {key for found in lost.values() for key in found}:
                mine = {name: found[key] for name, found in lost.items() if key in found}
                least, met = min(mine.values())
                self._able[key] = {name for name, (dark, _) in mine.items() if dark <= least + _band(least, met)}
        return self._able

    def left(self, layout: Layout, key: Key, size: int) -> list[Hashable]:
        """The meanings a key may have: those the lines read leave (``base``) and, where questions with it
        are answered, the answers as well (``alive``); none in a layout that explains fewer of those
        questions than another (``able``)."""
        if layout.name not in self.able().get(key, {layout.name}):
            return []
        kept = self.alive(layout)[0].get(key)
        return [meaning for meaning in self.base(layout, key, size) if kept is None or meaning in kept]

    def ways(self, case: Laid) -> list[tuple[Way, Hashable]]:
        """The ways of answering a question laid out. A reading is a layout and a meaning for every key of
        the question's statements, of those left (``left``); a way has a part for each key (a frame's names
        the layout with the meaning) and a last part, the echo. A reading under which the lines leave no
        arrangement gives one way and no answer. Otherwise it gives a way for "must" and for "could", said
        and denied, wherever that is so of exactly one answer that is a statement (``fits``) and the answers
        so far allow it of the sentence asking. A layout with too many arrangements of the question's things,
        or more than ``most`` readings of its keys, is left out."""
        out: list[tuple[Way, Hashable]] = []
        for layout in self.layouts:
            seen = self.seen(case, layout)
            if seen.models is None or not seen.keys:
                continue
            choices = [self.left(layout, key, seen.size) for key in seen.keys]
            if prod(len(choice) for choice in choices) > self.most:
                continue
            allowed = self.alive(layout)[1].get(case.asked, set(FITS))
            for given, held, told in self.readings(case, layout, choices):
                reading = tuple((("means", *key), (layout.name, meaning) if key[0] in (1, 2) else meaning)
                                for key, meaning in zip(seen.keys, given, strict=True))
                if not held:
                    out.append((reading, None))
                    continue
                out.extend(((*reading, ("echo", value if mode == "must" else (mode, value))), option)
                           for (mode, value), option in self.fits(held, told).items() if (mode, value) in allowed)
        return out
