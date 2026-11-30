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
from itertools import product
from math import prod
from typing import NamedTuple

import numpy as np
from nca.learning.signs import Way

from .layouts import APART, Layout
from .whole import FITS, Fit, Key, band, whole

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


class _Seen:
    """One question in one layout: its things, the arrangements, and which of them each statement holds in."""

    def __init__(self, case: Laid, layout: Layout, apart: frozenset[Key] = frozenset()) -> None:
        self.said = [*case.lines, *(statement for _, statement in case.options if statement is not None)]
        self.where = {thing: n for n, thing in enumerate(case.things)}
        self.size, self.layout, self.models = len(case.things), layout, layout.models(len(case.things))
        if self.models is None and apart and layout.parted is not None:
            classes = [sorted({self.where[other[0][0]] for other in self.said
                               if not isinstance(other, Count | Join) and (1, other[1]) == key and len(other[0]) == 1}) for key in sorted(apart)]
            self.models = layout.parted(self.size, [one for one in classes if one])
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
        if meaning == APART and len(found) == 1:
            alike = {other[0][0] for other in self.said if not isinstance(other, Count | Join) and other[1] == frame and len(other[0]) == 1}
            return np.all([first != self.models[:, self.where[thing]] for thing in alike - {found[0]}] or [np.ones(len(first), dtype=bool)], axis=0)
        return self.one[meaning](first) if len(found) == 1 else self.layout.two[meaning](first, self.models[:, self.where[found[1]]].astype(int))

    def holds(self, statement: Statement, meant: dict[Key, Hashable]) -> int:
        """The arrangements a statement holds in, as bits."""
        key = (statement, tuple(meant[one] for one in keys(statement)))
        if key not in self._known:
            self._known[key] = _bits(self.array(statement, meant))
        return self._known[key]


class Arranger:
    """Gives the ways of answering questions laid out, from the layouts, the questions read and the answers."""

    def __init__(self, layouts: Sequence[Layout], most: int = 3000, looked: int = 60, wide: int = 16) -> None:
        self.layouts, self.most, self.looked, self.wide = tuple(layouts), most, looked, wide
        self.read: list[Laid] = []
        self.told: list[tuple[Laid, Hashable]] = []
        self._seen: dict[tuple[Laid, str], _Seen] = {}
        self._parted: dict[tuple[Laid, str, frozenset[Key]], _Seen] = {}
        self._apart: dict[str, frozenset[Key]] = {}
        self._met: dict[str, dict[Key, set[int]]] = {}
        self._lit: dict[str, dict[Key, set[int]]] = {}
        self._base: dict[tuple[str, Key, int], list[Hashable]] = {}
        self._picked: tuple[object, list[tuple[Hashable, ...]] | None] = (None, None)
        self._first: dict[str, list[Key]] = {}
        self._alive: dict[str, tuple[dict[Key, set[Hashable]], dict[str, set[Fit]], dict[Key, tuple[int, int]]]] = {}
        self._able: dict[Key, set[str]] | None = None

    def take(self, cases: Iterable[Laid]) -> None:
        """The questions read, laid out; what they leave of each frame's meanings is worked out anew."""
        self.read = list(dict.fromkeys(cases))
        self._base.clear()
        self._first.clear()
        self._picked = (None, None)
        self._alive.clear()
        self._apart.clear()
        self._met.clear()
        self._lit.clear()
        self._able = None

    def tell(self, told: Iterable[tuple[Laid, Hashable]]) -> None:
        """The questions answered so far, laid out, each with its answer."""
        self.told = list(told)
        self._picked = (None, None)
        self._alive.clear()
        self._apart.clear()
        self._met.clear()
        self._lit.clear()
        self._able = None

    def seen(self, case: Laid, layout: Layout, tried: frozenset[Key] = frozenset()) -> _Seen:
        """A question in a layout. Where its arrangements are too many, those in which the things of each
        frame settled as setting things apart, or ``tried`` as such, are in places all different."""
        key = (case, layout.name)
        if key not in self._seen:
            self._seen[key] = _Seen(case, layout)
        apart = self._apart.get(layout.name, frozenset()) | tried
        if self._seen[key].models is None and apart:
            if (*key, apart) not in self._parted:
                self._parted[*key, apart] = _Seen(case, layout, apart)
            return self._parted[*key, apart]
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
            kept = [meaning for meaning in every if fails[meaning] <= least + band(least, len(mine))]
            self._base[at] = kept
        return self._base[at]

    def readings(self, case: Laid, layout: Layout, choices: Sequence[Sequence[Hashable]], wide: int = 1,
                 seen: _Seen | None = None) -> Iterable[tuple[tuple[Hashable, ...], int, dict[str, int]]]:
        """Each reading of a question's keys from the meanings given: the meanings, the arrangements its lines
        leave, and for each answer that is a statement the arrangements it holds in. A reading under which
        the lines leave nothing comes with none left. What the lines leave is kept frame by frame, so a reading
        that differs from the one before in its last frames only is not worked out from the start."""
        seen = seen or self.seen(case, layout)
        last = {key: at for at, key in enumerate(seen.keys)}
        rows: list[list[Statement]] = [[] for _ in seen.keys]
        for statement in case.lines:
            rows[max(last[key] for key in keys(statement))].append(statement)
        before: tuple[Hashable, ...] = ()
        left = [seen.full]
        for given in self.picked(layout, seen, choices, wide) or ():
            meant = dict(zip(seen.keys, given, strict=True))
            same = next((at for at, (one, other) in enumerate(zip(before, given, strict=False)) if one != other), len(before))
            del left[same + 1:]
            for level in range(same, len(given)):
                held = left[-1]
                for statement in rows[level] if held else ():
                    held &= seen.holds(statement, meant)
                left.append(held)
            before, held = given, left[-1]
            yield given, held, {} if not held else {option: seen.holds(statement, meant) for option, statement in case.options if statement is not None}

    def picked(self, layout: Layout, seen: _Seen, choices: Sequence[Sequence[Hashable]], wide: int = 1) -> list[tuple[Hashable, ...]] | None:
        """One reading of each family that renaming the places makes (``first``), or ``None`` where they are
        more than ``wide`` times ``most``. Along the frames that tell places apart, a meaning may be the one renaming puts
        in place ``r`` only if the places before it are taken: each by a frame of this question earlier in
        that order, or left to a frame earlier in the order that this question does not show. Where renaming
        gives a meaning one other only (a row read from its other end), the first such frame settles the end
        and the later ones are free. A frame whose meaning renaming leaves alone takes no place."""
        if prod(len(choice) for choice in choices) > 400 * wide * self.most:
            return None
        asked = (layout.name, seen.keys, seen.size, tuple(map(tuple, choices)), wide)
        if self._picked[0] != asked:
            self._picked = (asked, self._pick(layout, seen, choices, wide))
        return self._picked[1]

    def _pick(self, layout: Layout, seen: _Seen, choices: Sequence[Sequence[Hashable]], wide: int) -> list[tuple[Hashable, ...]] | None:
        """``picked``, counted out."""
        order = self.first(layout)
        mine = sorted((order.index(key), at) for at, key in enumerate(seen.keys) if key in order)
        free = [place - before for before, (place, _) in enumerate(mine)]
        ranks: dict[tuple[int, Hashable], tuple[int, int]] = {}
        for _, at in mine:
            for meaning in choices[at]:
                others = layout.renamed(meaning, seen.size)
                ranks[at, meaning] = (len(others), sum(repr(other) < repr(meaning) for other in others))
        seats = [at for _, at in mine]
        seats += [at for at in range(len(choices)) if at not in seats]
        rest = prod(len(choices[at]) for at in seats[len(mine):])
        fixed: list[tuple[int, ...]] = []
        def place(depth: int, used: frozenset[int], given: tuple[int, ...]) -> bool:
            """Each choice for the frames that tell places apart, taken in their order; false once too many."""
            if depth == len(mine):
                fixed.append(given)
                return len(fixed) * rest <= wide * self.most
            for number, meaning in enumerate(choices[seats[depth]]):
                others, rank = ranks[seats[depth], meaning]
                if others and sum(lower not in used for lower in range(rank)) > free[depth] and not (others == 1 and used):
                    continue
                if not place(depth + 1, used | {rank} if others else used, (*given, number)):
                    return False
            return True
        if rest and not place(0, frozenset(), ()):
            return None
        back = sorted(range(len(seats)), key=seats.__getitem__)
        found = sorted(tuple((*given, *loose)[at] for at in back)
                       for given in fixed for loose in product(*(range(len(choices[at])) for at in seats[len(mine):])))
        return [tuple(choices[at][number] for at, number in enumerate(one)) for one in found]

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
        against least often, within two standard errors, are kept; and so again until nothing changes; then
        by whole readings (``whole``). A question with more readings than can be looked at waits until
        what the others leave of its frames brings it within reach; one with more arrangements than can
        be built is read with every frame that may still set things apart taken to do so, and waits
        if that explains nothing. Last,
        for each frame, in how many of the answered questions with it nothing left explains the answer, and
        how many those questions are. In a layout of a family, a frame starts from what a smaller layout of
        the family left of it, if that one explained some question with it; unless fewer than half the
        questions with such frames are then explained, and the layout is sifted without."""
        if layout.name not in self._alive:
            seeds: dict[Key, set[Hashable]] = {}
            for other in self.layouts:
                if other.name == layout.name:
                    break
                if other.family and other.family == layout.family:
                    mine = set(layout.two) | set(layout.one(max((len(case.things) for case in self.read), default=2)))
                    for key, kept in self.alive(other)[0].items():
                        if kept & mine and self._lit[other.name].get(key):
                            seeds[key] = kept & mine
            best = self._sifted(layout, seeds)
            if seeds:
                met = set().union(*(best[3].get(key, set()) for key in seeds))
                if 2 * len(met & set().union(*best[4].values())) < len(met):
                    best = self._sifted(layout, {})
            again = self._again(layout, best[0], best[1], best[3])
            if again is not None:
                best = self._sifted(layout, again)
            self._alive[layout.name] = best[:3]
            self._met[layout.name], self._lit[layout.name], self._apart[layout.name] = best[3:]
        return self._alive[layout.name]

    def _again(self, layout: Layout, frames: dict[Key, set[Hashable]], asks: dict[str, set[Fit]],
               met: dict[Key, set[int]]) -> dict[Key, set[Hashable]] | None:
        """A second look at what the sifting dropped. A meaning dropped on the first few questions, while
        the other frames were still open, never came back. With the other frames as they were left, each
        meaning a frame may have is counted by the answered questions it explains; those within two
        standard errors of the most are the frame's meanings. Gives the frames so changed, or ``None``
        where none is."""
        out: dict[Key, set[Hashable]] | None = None
        for key in sorted(frames, key=repr):
            count: dict[Hashable, int] = {}
            looked = 0
            for at in sorted(met.get(key, ())):
                case, answer = self.told[at]
                seen = self.seen(case, layout)
                if seen.models is None:
                    continue
                every = self.base(layout, key, seen.size)
                if set(every) <= frames[key]:
                    break
                choices = [every if other == key else sorted(frames[other], key=repr) for other in seen.keys]
                if self.picked(layout, seen, choices, self.wide) is None:
                    continue
                looked += 1
                where = seen.keys.index(key)
                good = {given[where] for given, held, told in self.readings(case, layout, choices, self.wide, seen)
                        if held and any(option == answer and fit in asks[case.asked] for fit, option in self.fits(held, told).items())}
                for meaning in good:
                    count[meaning] = count.get(meaning, 0) + 1
            least = looked - max(count.values(), default=0)
            kept = {meaning for meaning, right in count.items() if looked - right <= least + band(least, looked)}
            if kept and kept != frames[key]:
                out = out or {other: set(left) for other, left in frames.items()}
                out[key] = kept
        return out

    def _sifted(self, layout: Layout, seeds: dict[Key, set[Hashable]]) -> tuple[
            dict[Key, set[Hashable]], dict[str, set[Fit]], dict[Key, tuple[int, int]], dict[Key, set[int]], dict[Key, set[int]], frozenset[Key]]:
        """``alive`` for one layout, each frame of ``seeds`` starting from the meanings given there."""
        frames: dict[Key, set[Hashable]] = {key: set(kept) for key, kept in seeds.items()}
        asks: dict[str, set[Fit]] = {}
        tables = []
        self._apart[layout.name] = frozenset(key for key, kept in frames.items() if kept == {APART})
        waiting = list(enumerate(self.told))
        tabled: list[int] = []
        while waiting:
            later = []
            for at, (case, answer) in waiting:
                seen = self.seen(case, layout)
                if not seen.keys:
                    continue
                choices = [[meaning for meaning in self.base(layout, key, seen.size) if key not in frames or meaning in frames[key]]
                           for key in seen.keys]
                wide, tried = choices, frozenset[Key]()
                if seen.models is None:
                    tried = frozenset(key for key, choice in zip(seen.keys, choices, strict=True) if key[0] == 1 and APART in choice)
                    seen = self.seen(case, layout, tried)
                    choices = [[APART] if key in tried else choice for key, choice in zip(seen.keys, choices, strict=True)]
                if seen.models is None or self.picked(layout, seen, choices, self.wide) is None:
                    later.append((at, (case, answer)))
                    continue
                found = []
                for given, held, told in self.readings(case, layout, choices, self.wide, seen):
                    fits = frozenset(fit for fit, option in self.fits(held, told).items() if option == answer) if held else frozenset()
                    if fits:
                        found.append((given, fits))
                if tried and not found:
                    later.append((at, (case, answer)))
                    continue
                tables.append((seen.keys, [set(choice) for choice in wide], case.asked, found))
                tabled.append(at)
                for key, choice in zip(seen.keys, wide, strict=True):
                    frames.setdefault(key, set()).update(choice)
                asks.setdefault(case.asked, set(FITS))
            if len(later) == len(waiting):
                break
            waiting = later
            for _ in range(8):
                against: dict[Hashable, dict[Hashable, int]] = {key: dict.fromkeys(kept, 0) for key, kept in [*frames.items(), *asks.items()]}
                met: dict[Hashable, int] = dict.fromkeys(against, 0)
                for keys, choices, asked, found in tables:
                    if not found:
                        continue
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
                    kept = {one for one, count in counts.items() if count <= least + band(least, met[key])}
                    mine = frames if key in frames else asks
                    if kept != mine[key]:  # type: ignore[index]
                        mine[key], changed = kept, True  # type: ignore[index]
                if not changed:
                    break
            whole(frames, asks, tables)
            self._apart[layout.name] = frozenset(key for key, kept in frames.items() if kept == {APART})
        lost: dict[Key, tuple[int, int]] = {}
        met_: dict[Key, set[int]] = {}
        lit: dict[Key, set[int]] = {}
        for at, (keys, _, asked, found) in zip(tabled, tables, strict=True):
            dark = not any(fits & asks[asked] and all(meaning in frames[key] for key, meaning in zip(keys, given, strict=True)) for given, fits in found)
            for key in keys:
                lost[key] = (lost.get(key, (0, 0))[0] + dark, lost.get(key, (0, 0))[1] + 1)
                met_.setdefault(key, set()).add(at)
                if not dark:
                    lit.setdefault(key, set()).add(at)
        return frames, asks, lost, met_, lit, self._apart[layout.name]

    def able(self) -> dict[Key, set[str]]:
        """For each frame of the answered questions, the layouts that leave unexplained the fewest of the
        questions with it, within two standard errors of the fewest; and of those, the ones in which the
        answers leave the frame fewest meanings: a layout that tells apart what no answer does is not needed.
        Layouts of one family count as one: a question is explained where any of them explains it."""
        if self._able is None:
            self._able = {}
            for layout in self.layouts:
                self.alive(layout)
            kin: dict[str, list[str]] = {}
            for layout in self.layouts:
                kin.setdefault(layout.family or layout.name, []).append(layout.name)
            for key in {key for found in self._met.values() for key in found}:
                mine = {}
                for family, names in kin.items():
                    met = set().union(*(self._met[name].get(key, set()) for name in names))
                    if met:
                        mine[family] = (len(met - set().union(*(self._lit[name].get(key, set()) for name in names))), len(met))
                least, most = min(mine.values())
                even = {family for family, (dark, _) in mine.items() if dark <= least + band(least, most)}
                open_ = {family: min(len(self._alive[name][0][key]) for name in kin[family] if key in self._alive[name][0]) for family in even}
                self._able[key] = {name for family in even if open_[family] == min(open_.values()) for name in kin[family]}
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
            self.alive(layout)
            seen = self.seen(case, layout)
            if seen.models is None or not seen.keys:
                continue
            choices = [self.left(layout, key, seen.size) for key in seen.keys]
            if self.picked(layout, seen, choices) is None:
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
