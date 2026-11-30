"""What statements leave of things' places, worked out by narrowing instead of listing every arrangement.

Each thing starts with every place. A test reads a few of the things and says, of rows of places for all the
things, in which it holds. A test narrows the things it reads: a place of one of them is dropped when no
choice of places for the others, among those they still have, makes the test hold. Tests are taken in turn
until nothing more is dropped; only then is a thing with several places left tried at each of them, and
narrowed again. A test of few things is tabled once over every place of each; one that reads too many
places at once waits until narrowing has brought it within reach, and holds at the latest of an arrangement
with every thing placed. A test is taken again only when a thing it reads has lost a place.

Nothing here knows what a test says: it is a function of rows of places.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from math import prod

import numpy as np

Test = tuple[tuple[int, ...], Callable[[np.ndarray], np.ndarray]]
Left = list[int]
Table = tuple[int] | tuple[list[int], list[int]] | np.ndarray | None


class _Spent(Exception):
    """More tries than allowed."""


def _grid(scope: tuple[int, ...], places: Sequence[np.ndarray], size: int) -> tuple[np.ndarray, np.ndarray]:
    """Every choice of the given places for the things of a scope: the choices, and rows of all things with them."""
    grid = np.stack(np.meshgrid(*places, indexing="ij"), axis=-1).reshape(-1, len(scope))
    rows = np.zeros((len(grid), size), dtype=np.int8)
    rows[:, scope] = grid
    return grid, rows


def _mask(held: np.ndarray) -> int:
    return sum(1 << int(place) for place in np.flatnonzero(held))


class Narrowing:
    """So many things in so many places under some tests. The places a thing keeps are the bits of a whole
    number; a test's table is worked out once: of one thing the places it holds at, of two things for each
    place of one the places of the other it holds with, of more the whole table."""

    def __init__(self, size: int, places: int, reach: int = 4096) -> None:
        self.size, self.places, self.reach = size, places, reach
        self._tables: dict[Callable[[np.ndarray], np.ndarray], Table] = {}

    def table(self, test: Test) -> Table:
        """Where a test holds, over every place of each thing it reads; ``None`` where that is out of reach."""
        scope, holds = test
        if holds not in self._tables:
            found: Table = None
            if scope and self.places ** len(scope) <= self.reach:
                whole = holds(_grid(scope, [np.arange(self.places)] * len(scope), self.size)[1]).reshape((self.places,) * len(scope))
                found = (_mask(whole),) if len(scope) == 1 else ([_mask(row) for row in whole], [_mask(row) for row in whole.T]) if len(scope) == 2 else whole
            self._tables[holds] = found
        return self._tables[holds]

    def _backed(self, test: Test, left: Left) -> list[int] | None:
        """The places each thing of a test keeps under it, or ``None`` where the test is out of reach."""
        scope, table = test[0], self.table(test)
        if isinstance(table, tuple) and len(table) == 1:
            return [left[scope[0]] & table[0]]
        if isinstance(table, tuple):
            first, second = left[scope[0]], left[scope[1]]
            first = sum(1 << place for place in range(self.places) if first >> place & 1 and table[0][place] & second)
            return [first, sum(1 << place for place in range(self.places) if second >> place & 1 and table[1][place] & first)]
        mine = [np.array([place for place in range(self.places) if left[thing] >> place & 1]) for thing in scope]
        if table is not None:
            kept = table[np.ix_(*mine)]
            return [_mask(np.isin(np.arange(self.places), places[kept.any(axis=tuple(other for other in range(len(scope)) if other != axis))]))
                    for axis, places in enumerate(mine)]
        if not scope or prod(len(places) for places in mine) > self.reach:
            return None
        grid, rows = _grid(scope, mine, self.size)
        held = grid[test[1](rows)]
        return [_mask(np.isin(np.arange(self.places), held[:, axis])) for axis in range(len(scope))]

    def narrowed(self, left: Left, tests: Sequence[Test]) -> Left | None:
        """The places each thing keeps once every test within reach supports each of them; ``None`` where
        some thing keeps none. A test is taken again only when a thing it reads has lost a place."""
        left = list(left)
        reading: dict[int, list[int]] = {}
        for number, (scope, _) in enumerate(tests):
            for thing in scope:
                reading.setdefault(thing, []).append(number)
        waiting, queued = deque(range(len(tests))), [True] * len(tests)
        while waiting:
            number = waiting.popleft()
            queued[number] = False
            backed = self._backed(tests[number], left)
            for thing, still in zip(tests[number][0], backed or (), strict=False):
                if still != left[thing]:
                    if not still:
                        return None
                    left[thing] = still
                    for other in reading[thing]:
                        if not queued[other] and (other != number or len(tests[number][0]) > 2):
                            waiting.append(other)
                            queued[other] = True
        return left

    def one(self, left: Left, tests: Sequence[Test], tries: list[int]) -> np.ndarray | None:
        """An arrangement in which every test holds, or ``None`` where there is none."""
        found = self.narrowed(left, tests)
        if found is None:
            return None
        counts = [places.bit_count() for places in found]
        if max(counts) == 1:
            row = np.array([[places.bit_length() - 1 for places in found]], dtype=np.int8)
            return row[0] if all(test(row)[0] for _, test in tests) else None
        tries[0] -= 1
        if tries[0] < 0:
            raise _Spent
        thing = min((thing for thing, count in enumerate(counts) if count > 1), key=counts.__getitem__)
        for place in range(self.places):
            if found[thing] >> place & 1:
                row_ = self.one([*found[:thing], 1 << place, *found[thing + 1:]], tests, tries)
                if row_ is not None:
                    return row_
        return None

    def witnesses(self, lines: Sequence[Test], asks: Sequence[Test], tries: int = 40) -> np.ndarray | None:
        """A few arrangements in which every line holds, enough to show of each test asked whether it holds
        in all of them, in some, or in none: where some arrangement has it hold, one such is among them, and
        one where it fails likewise. No rows where the lines leave nothing; ``None`` where that was not
        settled within so many tries."""
        spent = [tries]
        try:
            start = self.narrowed([(1 << self.places) - 1] * self.size, lines)
            first = None if start is None else self.one(start, lines, spent)
            if start is None or first is None:
                return np.zeros((0, self.size), dtype=np.int8)
            rows = [first]
            for scope, test in asks:
                for want in (True, False):
                    if not (test(np.array(rows)) == want).any():
                        more = self.one(start, [*lines, (scope, lambda found, test=test, want=want: test(found) == want)], spent)  # type: ignore[misc]
                        if more is not None:
                            rows.append(more)
            return np.array(rows, dtype=np.int8)
        except _Spent:
            return None
