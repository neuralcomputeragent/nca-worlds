"""Things laid out in places, with every arrangement tried.

A layout says how things may be placed: in a row, each thing in a place of its own, or in a few groups, any number
to a group. A statement is of two things (one before the other, next to it, in the same group) or of one thing (it
is in this place, in that group); what a frame means is one such relation of places, and which one is not
written anywhere: the reasoner learns it from answers. A statement may also count (of how many of some things a
statement of one thing holds: exactly, at most or at least so many) or join two statements (in one of the ways
two statements can be true or not together); what the words that count or join mean is learned likewise. Under a reading, the lines of a question leave some of the
arrangements, and an answer that is itself a statement holds in all of them, in some, or in none. Whether a
question wants the answer that must hold or one that could is learned as well. Before any answer, a meaning
under which a frame's own lines, in the questions read, leave no arrangement more often than a few misread
questions would is dropped. A reading explains an answered question when under it the right answer alone must
hold, or alone could; answers may be wrong, so the meanings kept are those of the whole readings, one meaning
for every frame, that leave the fewest answered questions unexplained (``whole``).

Arrangements are kept as the bits of one whole number, so that what several statements leave together is one
``and``. Nothing here knows what any word says.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from itertools import product
from math import prod
from typing import Any

import numpy as np
from nca.learning.signs import Way

from .laid import COUNTS, JOINS, Laid, Statement, _Seen
from .laid import keys as keyed
from .layouts import APART, Layout
from .whole import FITS, Fit, Key, band, upper, whole


class Arranger:
    """Gives the ways of answering questions laid out, from the layouts, the questions read and the answers."""

    def __init__(self, layouts: Sequence[Layout], most: int = 3000, looked: int = 60, wide: int = 16, kept: int = 2_000_000) -> None:
        self.layouts, self.most, self.looked, self.wide, self.kept = tuple(layouts), most, looked, wide, kept
        self.read: list[Laid] = []
        self.told: list[tuple[Laid, Hashable]] = []
        self._seen: dict[tuple[Laid, str], _Seen] = {}
        self._parted: dict[tuple[Laid, str, frozenset[Key]], _Seen] = {}
        self._apart: dict[str, frozenset[Key]] = {}
        self._met: dict[str, dict[Key, set[int]]] = {}
        self._lit: dict[str, dict[Key, set[int]]] = {}
        self._base: dict[tuple[str, Key, int], list[Hashable]] = {}
        self._picked: dict[object, tuple[int, list[tuple[Hashable, ...]] | None]] = {}
        self._kept = 0
        self._first: dict[str, list[Key]] = {}
        self._passed: dict[str, set[Key]] = {}
        self._share: dict[tuple[str, Key, Hashable], float] = {}
        self._alive: dict[str, tuple[dict[Key, set[Hashable]], dict[str, set[Fit]], dict[Key, tuple[int, int]]]] = {}
        self._able: dict[Key, set[str]] | None = None

    def take(self, cases: Iterable[Laid]) -> None:
        """The questions read, laid out; what they leave of each frame's meanings is worked out anew."""
        self.read = list(dict.fromkeys(cases))
        self._base.clear()
        self._first.clear()
        self._picked.clear()
        self._kept = 0
        self._alive.clear()
        self._passed.clear()
        self._share.clear()
        self._apart.clear()
        self._met.clear()
        self._lit.clear()
        self._able = None

    def tell(self, told: Iterable[tuple[Laid, Hashable]]) -> None:
        """The questions answered so far, laid out, each with its answer."""
        self.told = list(told)
        self._picked.clear()
        self._kept = 0
        self._alive.clear()
        self._passed.clear()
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
                for key in {key for line in case.lines for key in keyed(line) if key[0] in (1, 2)}:
                    said[key] = said.get(key, 0) + 1
            size = max((len(case.things) for case in self.read), default=2)
            turning = [key for key in said if any(layout.renamed(meaning, size) for meaning in (layout.two if key[0] == 2 else layout.one(size)))]
            self._first[layout.name] = sorted(turning, key=lambda key: (said[key], key), reverse=True)
        return self._first[layout.name]

    def base(self, layout: Layout, key: Key, size: int) -> list[Hashable]:
        """The meanings a key may have, in a layout, among ``size`` things, before any answer. Words that
        count: exactly, at most or at least so many; words that join: each way two statements can be true or
        not together, but for all and none. A frame: those under which the frame's own lines in the questions
        read, at most ``looked`` of them, fail to leave any arrangement least often, or no more often than
        that least allows (``upper``: a question read wrongly may fail under the right meaning); for the frames the places are told apart by (``first``), of a meaning and what it
        becomes when the places are renamed, the first for the first frame, one of the first two for the next."""
        if key[0] in ("count", "join"):
            return list(COUNTS if key[0] == "count" else JOINS)
        at = (layout.name, key, size)
        if at not in self._base:
            every = list(layout.two if key[0] == 2 else layout.one(size))
            mine = [case for case in self.read if any(keyed(line) == [key] for line in case.lines)][:self.looked]
            fails = dict.fromkeys(every, 0)
            for case in mine:
                seen = self.seen(case, layout)
                if seen.models is None:
                    continue
                lines = [line for line in case.lines if keyed(line) == [key]]
                for meaning in every:
                    if key[0] == 1 and meaning not in seen.one:
                        continue
                    held = seen.full
                    for line in lines:
                        held &= seen.holds(line, {key: meaning})
                    fails[meaning] += not held
            least = min(fails.values(), default=0)
            kept = [meaning for meaning in every if fails[meaning] <= max(least + band(least, len(mine)), upper(least, len(mine)))]
            self._base[at] = kept
        return self._base[at]

    def share(self, layout: Layout, key: Key, meaning: Hashable) -> float:
        """In what share of arrangements a statement with a frame holds under a meaning: by the first
        question read that says the frame of things by itself, over its arrangements, or over rows of
        places drawn at random where they are not built. A word that joins: the share of the four ways two
        statements can be true or not in which it holds; a word that counts: all."""
        if key[0] == "join":
            return int(meaning).bit_count() / 4  # type: ignore[call-overload]
        at = (layout.name, key, meaning)
        if at not in self._share:
            self._share[at] = 1.0
            for case in self.read if key[0] in (1, 2) else ():
                line = next((line for line in case.lines if keyed(line) == [key]), None)
                seen = self.seen(case, layout)
                if line is not None and (seen.models is not None or seen.narrow) and (key[0] == 2 or meaning in seen.one):
                    rows = seen.models if seen.models is not None else np.random.default_rng(0).integers(0, layout.places, (512, seen.size), dtype=np.int8)
                    self._share[at] = float(seen.array(line, {key: meaning}, rows).mean()) if len(rows) else 1.0
                    break
        return self._share[at]

    def readings(self, case: Laid, layout: Layout, choices: Sequence[Sequence[Hashable]], wide: int = 1,
                 seen: _Seen | None = None, tries: int = 40) -> Iterable[tuple[tuple[Hashable, ...], int, dict[str, int]]]:
        """Each reading of a question's keys from the meanings given: the meanings, the arrangements its lines
        leave, and for each answer that is a statement the arrangements it holds in. A reading under which
        the lines leave nothing comes with none left; so does one that narrowing does not settle within
        ``tries``, where the arrangements are not built. What the lines leave is kept frame by frame, so a reading
        that differs from the one before in its last frames only is not worked out from the start; and the
        lines whose frames have one meaning each are taken first, the readings then worked out over the
        arrangements those leave alone (the arrangements come numbered among those)."""
        seen = seen or self.seen(case, layout)
        if seen.narrow:
            for given in self.picked(layout, seen, choices, wide) or ():
                found = seen.shown(case, dict(zip(seen.keys, given, strict=True)), tries)
                yield (given, 0, {}) if found is None or not found[0] else (given, *found)
            return
        base, open_ = seen.full, []
        for statement in case.lines:
            if all(len(choices[n]) == 1 for n in seen.quick(statement)[0]):
                base &= seen.holds(statement, {key: choice[0] for key, choice in zip(seen.keys, choices, strict=True) if len(choice) == 1})
            else:
                open_.append(statement)
        if not base:
            for given in self.picked(layout, seen, choices, wide) or ():
                yield given, 0, {}
            return
        if base != seen.full:
            seen = seen.cut(base)
        rows: list[list[tuple[tuple[int, ...], dict[tuple[Hashable, ...], int], Statement]]] = [[] for _ in seen.keys]
        for statement in open_:
            quick = seen.quick(statement)
            rows[max(quick[0])].append(quick)
        asked = [(option, *seen.quick(statement)) for option, statement in case.options if statement is not None]
        before: tuple[Hashable, ...] = ()
        left = [seen.full]
        for given in self.picked(layout, seen, choices, wide) or ():
            same = 0
            for one, other in zip(before, given, strict=False):
                if one != other:
                    break
                same += 1
            del left[same + 1:]
            for level in range(same, len(given)):
                held = left[-1]
                for at, known, statement in rows[level] if held else ():
                    mine = tuple([given[n] for n in at])
                    bits = known.get(mine)
                    if bits is None:
                        bits = known[mine] = seen.holds(statement, dict(zip(seen.keys, given, strict=True)))
                    held &= bits
                left.append(held)
            before, held = given, left[-1]
            told: dict[str, int] = {}
            for option, at, known, statement in asked if held else ():
                mine = tuple([given[n] for n in at])
                bits = known.get(mine)
                if bits is None:
                    bits = known[mine] = seen.holds(statement, dict(zip(seen.keys, given, strict=True)))
                told[option] = bits
            yield given, held, told

    def picked(self, layout: Layout, seen: _Seen, choices: Sequence[Sequence[Hashable]], wide: int = 1,
               reach: int | None = None) -> list[tuple[Hashable, ...]] | None:
        """One reading of each family that renaming the places makes (``first``), or ``None`` where they are
        more than ``wide`` times ``most``, or than ``looked`` where the arrangements are not built and each
        reading costs a search, or than ``reach`` where that is given and less. Along the frames that tell places apart, a meaning may be the one renaming puts
        in place ``r`` only if the places before it are taken: each by a frame of this question earlier in
        that order, or left to a frame earlier in the order that this question does not show. Where renaming
        gives a meaning one other only (a row read from its other end), the first such frame settles the end
        and the later ones are free. A frame whose meaning renaming leaves alone takes no place. What was counted out is kept from one
        pass to the next, up to ``kept`` readings in all."""
        if prod(len(choice) for choice in choices) > 400 * wide * self.most:
            return None
        most = min(self.looked if seen.narrow else wide * self.most, reach or wide * self.most)
        asked = (layout.name, tuple(seen.keys), seen.size, tuple(map(tuple, choices)))
        if asked not in self._picked or (self._picked[asked][1] is None and self._picked[asked][0] < most):
            if self._kept > self.kept:
                self._picked.clear()
                self._kept = 0
            self._picked[asked] = (most, self._pick(layout, seen, choices, most))
            self._kept += len(self._picked[asked][1] or ())
        found = self._picked[asked][1]
        return None if found is None or len(found) > most else found

    def _pick(self, layout: Layout, seen: _Seen, choices: Sequence[Sequence[Hashable]], most: int) -> list[tuple[Hashable, ...]] | None:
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
                return len(fixed) * rest <= most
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
        Each question read is a table of the readings of its own frames that explain it, and the meanings
        kept are those of the whole readings leaving the fewest tables unexplained (``whole``): widely while
        more questions wait, by what says most where none comes within reach, and at the last one reading
        with what cannot be told from it. The questions with the fewest readings are taken first (at most
        ``looked``, then eight times as many whenever none is left within that), so that what they settle
        shortens the rest. A question with more readings than can be looked at waits until
        what the others leave of its frames brings it within reach; one with more arrangements than can
        be built is read with every frame that may still set things apart taken to do so, and waits
        if that explains nothing. Last,
        for each frame, in how many of the answered questions with it nothing left explains the answer, and
        how many those questions are. In a layout of a family, a frame starts from what a smaller layout of
        the family left of it, if that one explained some question with it: once as they are, and once as
        they all become when the smaller layout's places are renamed and then this one's (a last place is
        another number among more places), whichever start explains more; a question that a smaller layout of the family explained is left out, for
        with places to spare it is explained by looser meanings as well; where fewer than half the
        questions with such frames are then explained, the layout is sifted without as well, and that is
        kept if it explains more of them."""
        if layout.name not in self._alive:
            seeds: dict[Key, set[Hashable]] = {}
            moved: dict[Key, set[Hashable]] = {}
            done: set[int] = set()
            for other in self.layouts:
                if other.name == layout.name:
                    break
                if other.family and other.family == layout.family:
                    size = max((len(case.things) for case in self.read), default=2)
                    mine = set(layout.two) | set(layout.one(size))
                    for key, kept in self.alive(other)[0].items():
                        far = {last for meaning in kept for near in other.renamed(meaning, size) or [None]
                               for last in ([meaning] if near is None else layout.renamed(near, size) or [near])}
                        if kept & mine and far & mine and self._lit[other.name].get(key):
                            seeds[key], moved[key] = kept & mine, far & mine
                    done |= set().union(*self._lit[other.name].values())
                    self._passed.setdefault(layout.name, set()).update(key for key, lit in self._lit[other.name].items() if lit)

            def lit(found: tuple[Any, ...]) -> int:
                return len(set().union(*(found[3].get(key, set()) for key in seeds)) & set().union(*found[4].values()))

            best = self._sifted(layout, seeds, done)
            if moved != seeds:
                best = max(best, self._sifted(layout, moved, done), key=lit)
            if seeds and 2 * lit(best) < len(set().union(*(best[3].get(key, set()) for key in seeds))):
                best = max(best, self._sifted(layout, {}, done), key=lit)
            self._apart[layout.name] = best[5]
            again = self._again(layout, best[0], best[1], best[3])
            if again is not None:
                best = self._sifted(layout, again, done)
            self._held(layout, best[0])
            self._alive[layout.name] = best[:3]
            self._met[layout.name], self._lit[layout.name], self._apart[layout.name] = best[3:]
        return self._alive[layout.name]

    def _held(self, layout: Layout, frames: dict[Key, set[Hashable]]) -> None:
        """What the answers leave open, settled by every question read, answered or not. The lines of a
        question hold together, so they leave some arrangement under the right reading; under a meaning
        that says more than the right one they often leave none. For a frame left several meanings, each
        is counted by the questions with it in which the lines leave nothing, the other frames as they
        were left; kept are those that fail no more often than the least allows (``upper``: the lines of a
        question read wrongly leave nothing under the right meaning too). A meaning that says less than
        the right one is not told from it this way. By at most ``looked`` questions with the frame, and only
        where the arrangements are built."""
        for key in sorted(frames, key=repr):
            if len(frames[key]) < 2 or key[0] not in (1, 2):
                continue
            fails, looked = dict.fromkeys(sorted(frames[key], key=repr), 0), 0
            for case in self.read:
                seen = self.seen(case, layout)
                if key not in seen.keys or seen.models is None or any(other not in frames for other in seen.keys):
                    continue
                every = {meaning: [[meaning] if other == key else sorted(frames[other], key=repr) for other in seen.keys] for meaning in fails}
                if any(self.picked(layout, seen, choices, self.wide, 8 * self.looked) is None for choices in every.values()):
                    continue
                looked += 1
                for meaning, choices in every.items():
                    fails[meaning] += not any(held for _, held, _ in self.readings(case, layout, choices, self.wide, seen))
                if looked == self.looked:
                    break
            least = min(fails.values())
            frames[key] = {meaning for meaning, failed in fails.items() if failed <= max(least + band(least, looked), upper(least, looked))}

    def _again(self, layout: Layout, frames: dict[Key, set[Hashable]], asks: dict[str, set[Fit]],
               met: dict[Key, set[int]]) -> dict[Key, set[Hashable]] | None:
        """A second look at what the sifting dropped. A meaning dropped on the first few questions, while
        the other frames were still open, never came back. With the other frames as they were left, each
        meaning a frame may have is counted by the answered questions it explains; those within two
        standard errors of the most are the frame's meanings: by the questions with
        at most eight times ``looked`` readings. Gives the frames so changed, or ``None`` where none is."""
        out: dict[Key, set[Hashable]] | None = None
        for key in sorted(frames, key=repr):
            count: dict[Hashable, int] = {}
            looked = 0
            for at in sorted(met.get(key, ())):
                case, answer = self.told[at]
                seen = self.seen(case, layout)
                if seen.models is None and not seen.narrow:
                    continue
                every = self.base(layout, key, seen.size)
                if set(every) <= frames[key]:
                    break
                choices = [every if other == key else sorted(frames[other], key=repr) for other in seen.keys]
                if self.picked(layout, seen, choices, self.wide, 8 * self.looked) is None:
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

    def _sifted(self, layout: Layout, seeds: dict[Key, set[Hashable]], done: Iterable[int] = ()) -> tuple[
            dict[Key, set[Hashable]], dict[str, set[Fit]], dict[Key, tuple[int, int]], dict[Key, set[int]], dict[Key, set[int]], frozenset[Key]]:
        """``alive`` for one layout, each frame of ``seeds`` starting from the meanings given there, the
        answered questions numbered in ``done`` left out."""
        frames: dict[Key, set[Hashable]] = {key: set(kept) for key, kept in seeds.items()}
        asks: dict[str, set[Fit]] = {}
        tables = []
        self._apart[layout.name] = frozenset(key for key, kept in frames.items() if kept == {APART})
        waiting = [(at, one) for at, one in enumerate(self.told) if at not in set(done)]
        tabled: list[int] = []
        reach, strict = self.looked, False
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
                    parted = self.seen(case, layout, tried)
                    if parted.models is None:
                        tried = frozenset()
                    else:
                        seen, choices = parted, [[APART] if key in tried else choice for key, choice in zip(seen.keys, choices, strict=True)]
                if (seen.models is None and not seen.narrow) or self.picked(layout, seen, choices, self.wide, reach) is None:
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
                if reach < self.wide * self.most:
                    reach *= 8
                elif strict:
                    break
                else:
                    strict, reach = True, self.looked
                    whole(frames, asks, tables, "stuck", lambda key, meaning: self.share(layout, key, meaning))
                    self._apart[layout.name] = frozenset(key for key, kept in frames.items() if kept == {APART})
                continue
            waiting, strict = later, False
            whole(frames, asks, tables, "more" if later else "last", lambda key, meaning: self.share(layout, key, meaning))
            self._apart[layout.name] = frozenset(key for key, kept in frames.items() if kept == {APART})
        if waiting and tables:
            whole(frames, asks, tables, "last", lambda key, meaning: self.share(layout, key, meaning))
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
        questions than another (``able``), and none where every answered question with it was explained
        by a smaller layout of the family and so left out of this one's sifting."""
        if layout.name not in self.able().get(key, {layout.name}):
            return []
        kept = self.alive(layout)[0].get(key)
        if kept is None and key in self._passed.get(layout.name, ()):
            return []
        return [meaning for meaning in self.base(layout, key, size) if kept is None or meaning in kept]

    def ways(self, case: Laid) -> list[tuple[Way, Hashable]]:
        """The ways of answering a question laid out. A reading is a layout and a meaning for every key of
        the question's statements, of those left (``left``); a way has a part for each key (a frame's names
        the layout with the meaning) and a last part, the echo. A reading under which the lines leave no
        arrangement gives one way and no answer. Otherwise it gives a way for "must" and for "could", said
        and denied, wherever that is so of exactly one answer that is a statement (``fits``) and the answers
        so far allow it of the sentence asking. A layout with more than ``most`` readings of the question's
        keys is left out; one whose arrangements are not built gives ways by narrowing, or is left out where
        it has no places to narrow, and then a reading that leaves no arrangement gives no way."""
        out: list[tuple[Way, Hashable]] = []
        for layout in self.layouts:
            self.alive(layout)
            seen = self.seen(case, layout)
            if (seen.models is None and not seen.narrow) or not seen.keys:
                continue
            choices = [self.left(layout, key, seen.size) for key in seen.keys]
            if self.picked(layout, seen, choices) is None:
                continue
            allowed = self.alive(layout)[1].get(case.asked, set(FITS))
            for given, held, told in self.readings(case, layout, choices, tries=400):
                reading = tuple((("means", *key), (layout.name, meaning) if key[0] in (1, 2) else meaning)
                                for key, meaning in zip(seen.keys, given, strict=True))
                if not held:
                    if not seen.narrow:
                        out.append((reading, None))
                    continue
                out.extend(((*reading, ("echo", value if mode == "must" else (mode, value))), option)
                           for (mode, value), option in self.fits(held, told).items() if (mode, value) in allowed)
        return out
