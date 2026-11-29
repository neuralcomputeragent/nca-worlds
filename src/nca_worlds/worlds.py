"""Small worlds and one way of reasoning in all of them.

A world is a handful of values and one or two yes-or-no relations between two values. From these alone are worked
out, by trying every case: the kinds of pair there are (which relations hold of a pair, either way round), what two
kinds of pair in a row allow of the ends, and so, by narrowing every pair of things through every third until
nothing changes, what a set of lines allows of two things asked about. A meaning, what a frame may stand for, is
one relation, said or denied, one way round or the other. Nothing here knows what any sentence says.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence

Meaning = tuple[str, bool, bool]
Line = tuple[Hashable, int, Hashable]


class World:
    """Values, the relations between two of them, and all that follows from those by trying every case."""

    def __init__(self, name: str, values: Sequence[object], relations: Mapping[str, Callable[[object, object], bool]]) -> None:
        self.name = name
        tests = list(relations.values())

        held = [[tuple(test(a, b) for test in tests) for b in values] for a in values]
        size = range(len(values))
        of = [[held[i][j] + held[j][i] for j in size] for i in size]
        self.kinds = sorted({one for row in of for one in row})
        at = {one: 1 << n for n, one in enumerate(self.kinds)}
        self.all = (1 << len(self.kinds)) - 1
        turned = {one: at[one[len(tests):] + one[:len(tests)]] for one in self.kinds}
        self.turn = [sum(turned[one] for n, one in enumerate(self.kinds) if mask >> n & 1) for mask in range(self.all + 1)]
        self.pair = [[0] * len(self.kinds) for _ in self.kinds]
        place = {one: n for n, one in enumerate(self.kinds)}
        where = [[place[one] for one in row] for row in of]
        bit = [[1 << one for one in row] for row in where]
        for i in size:
            first, onward = where[i], bit[i]
            for j in size:
                into, second = self.pair[first[j]], where[j]
                for k in size:
                    into[second[k]] |= onward[k]
        self.meanings: dict[Meaning, int] = {}
        for n, relation in enumerate(relations):
            for back in (False, True):
                for said in (True, False):
                    mask = sum(at[one] for one in self.kinds if one[n + (len(tests) if back else 0)] == said)
                    if mask not in self.meanings.values():
                        self.meanings[relation, back, said] = mask
        self._then: dict[tuple[int, int], int] = {}
        single = [1 << n for n in range(len(self.kinds))]
        self.open = all(self.then(self.all, one) == self.all == self.then(one, self.all) for one in single)
        self.table = ([[self.then(first, second) for second in range(self.all + 1)] for first in range(self.all + 1)]
                      if len(self.kinds) <= 4 else None)

    def then(self, first: int, second: int) -> int:
        """The kinds of pair the ends may be when the first two are of these kinds and the last two of those."""
        key = (first, second)
        if key not in self._then:
            out = 0
            for a in range(len(self.kinds)):
                if first >> a & 1:
                    for b in range(len(self.kinds)):
                        if second >> b & 1:
                            out |= self.pair[a][b]
            self._then[key] = out
        return self._then[key]

    def allowed(self, lines: Sequence[Line], asked: tuple[Hashable, Hashable]) -> int | None:
        """The kinds of pair the lines allow the two things asked about to be, or ``None`` where the lines cannot
        all hold or one thing is asked about twice. A line is a thing, the kinds its frame allows, a thing."""
        if asked[0] == asked[1]:
            return None
        where: dict[Hashable, int] = {}
        for thing in [thing for a, _, b in lines for thing in (a, b)] + list(asked):
            where.setdefault(thing, len(where))
        size = len(where)
        net = [[self.all] * size for _ in range(size)]
        for a, mask, b in lines:
            i, j = where[a], where[b]
            if i != j:
                net[i][j] &= mask
                net[j][i] &= self.turn[mask]
                if not net[i][j]:
                    return None
        full, table, skip, turn = self.all, self.table, self.open, self.turn
        changed = True
        while changed:
            changed = False
            for k in range(size):
                through = net[k]
                for i in range(size):
                    first = net[i][k]
                    if i == k or (skip and first == full):
                        continue
                    row = net[i]
                    onward = None if table is None else table[first]
                    for j in range(size):
                        second = through[j]
                        if j == i or j == k or (skip and second == full):
                            continue
                        old = row[j]
                        new = old & (self.then(first, second) if onward is None else onward[second])
                        if new != old:
                            if not new:
                                return None
                            row[j], net[j][i], changed = new, turn[new], True
        return net[where[asked[0]]][where[asked[1]]]

    def said(self, allowed: int, mask: int, turned: bool = False) -> bool:
        """Whether what a meaning says, or says the other way round, holds whichever of the allowed kinds the
        pair is."""
        return allowed & ~(self.turn[mask] if turned else mask) == 0

    def denied(self, allowed: int, mask: int) -> bool:
        """Whether what a meaning says holds of none of the allowed kinds."""
        return allowed & mask == 0

    def follows(self, allowed: int) -> tuple[bool, ...]:
        """Which meanings hold whichever of the allowed kinds the pair is."""
        return tuple(allowed & ~mask == 0 for mask in self.meanings.values())


def _subsets(size: int) -> list[frozenset[int]]:
    return [frozenset(n for n in range(size) if mask >> n & 1) for mask in range(1 << size)]


def worlds() -> dict[str, World]:
    """Three small worlds: two marks that are the same or not; three ranks, one under another or not; the sets of
    five things, the empty one among them, one within another or not and two apart or not."""
    return {
        "marks": World("marks", [0, 1], {"same": lambda a, b: a == b}),
        "ranks": World("ranks", [0, 1, 2], {"under": lambda a, b: a < b}),  # type: ignore[operator]
        "sets": World("sets", _subsets(5), {"within": lambda a, b: a <= b, "apart": lambda a, b: not (a & b)}),  # type: ignore[operator]
    }
