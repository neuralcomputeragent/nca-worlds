"""Meanings sifted by whole readings: one reading of every frame together that leaves the fewest answers unexplained.

Each answered question is a list of the readings of its own frames that explain it. A whole reading gives
every frame one meaning; it leaves a question unexplained when its meanings there are in no row of the list.
Answers may be wrong, so no whole reading need explain them all: the ones leaving the fewest unexplained are
sought, by giving the frames meanings one at a time and leaving a branch once the questions that no row can
explain any more are too many.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable
from math import inf, log, sqrt

import numpy as np

Key = tuple[Hashable, str]
Fit = tuple[str, bool]
FITS: tuple[Fit, ...] = (("must", True), ("must", False), ("could", True), ("could", False))
Table = tuple[list[Key], list[set[Hashable]], str, list[tuple[tuple[Hashable, ...], frozenset[Fit]]]]


def band(least: int, met: int) -> float:
    """Two standard errors of a count of ``least`` in ``met``."""
    return 2 * sqrt(least * (1 - least / max(met, 1)))


def upper(least: int, met: int) -> float:
    """The most a count may be in ``met`` when the least seen is ``least``: the upper end, at two standard
    errors, of the share it may have (Wilson's interval). At a count of nothing it is nearly four."""
    share, wide = least / max(met, 1), 4 / max(met, 1)
    return met * (share + wide / 2 + 2 * sqrt(share * (1 - share) / max(met, 1) + wide * wide / 16)) / (1 + wide)


class _Spent(Exception):
    """More steps than allowed."""


class _Search:
    """The answered questions as tables of rows over numbered frames, and the search among whole readings."""

    def __init__(self, slots: dict[Hashable, list[Hashable]], looked: list[tuple[list[Hashable], list[tuple[Hashable, ...]]]]) -> None:
        self.slots, self.keys = slots, [keys for keys, _ in looked]
        number = {slot: {choice: at for at, choice in enumerate(choices)} for slot, choices in slots.items()}
        self.rows = [np.array([[number[slot][choice] for slot, choice in zip(keys, row, strict=True)] for row in rows], dtype=np.int16).reshape(len(rows), len(keys))
                     for keys, rows in looked]
        self.met: dict[Hashable, list[tuple[int, int]]] = {slot: [] for slot in slots}
        for table, (keys, _) in enumerate(looked):
            for column, slot in enumerate(keys):
                self.met[slot].append((table, column))
        self.order = sorted((slot for slot in slots if self.met[slot]), key=lambda slot: (-len(self.met[slot]), repr(slot)))
        self.none = sum(not len(rows) for rows in self.rows)
        self.steps = self.dead = 0
        self.cost = 0.0

    def reading(self, bound: float, fixed: tuple[Hashable, int] | None = None, steps: int = 4000,
                costs: dict[Hashable, list[float]] | None = None, under: float = inf) -> dict[Hashable, int] | None:
        """A whole reading, as the number of each frame's meaning, that leaves at most ``bound`` questions
        unexplained and holds the meaning ``fixed`` if one is given; ``None`` where there is none. With
        ``costs`` for the meanings, one whose costs sum to less than ``under``, the cheap meanings tried first."""
        order = self.order if fixed is None else [fixed[0], *(slot for slot in self.order if slot != fixed[0])]
        live: list[np.ndarray | None] = [np.ones(len(rows), dtype=bool) if len(rows) else None for rows in self.rows]
        given: dict[Hashable, int] = {}
        self.steps = steps

        rest = [0.0] * (len(order) + 1)
        for depth in range(len(order) - 1, -1, -1):
            rest[depth] = rest[depth + 1] + (min(costs[order[depth]]) if costs else 0.0)

        def placed(depth: int, dead: int, cost: float = 0.0) -> bool:
            if depth == len(order):
                self.dead, self.cost = dead, cost
                return True
            self.steps -= 1
            if self.steps < 0:
                raise _Spent
            slot = order[depth]
            mine = [(table, column) for table, column in self.met[slot] if live[table] is not None]
            held = np.zeros(len(self.slots[slot]), dtype=np.int32)
            for table, column in mine:
                held[np.unique(self.rows[table][live[table], column])] += 1
            choices = [fixed[1]] if fixed is not None and slot == fixed[0] else sorted(
                range(len(held)), key=lambda choice: (costs[slot][choice], -held[choice]) if costs else -held[choice])
            for choice in choices:
                lost, paid = dead + len(mine) - int(held[choice]), cost + (costs[slot][choice] if costs else 0.0)
                if lost > bound or (costs is not None and paid + rest[depth + 1] >= under):
                    continue
                before = [live[table] for table, _ in mine]
                for table, column in mine:
                    still = live[table] & (self.rows[table][:, column] == choice)  # type: ignore[operator]
                    live[table] = still if still.any() else None
                given[slot] = choice
                if placed(depth + 1, lost, paid):
                    return True
                for (table, _), was in zip(mine, before, strict=True):
                    live[table] = was
            return False

        return dict(given) if placed(0, self.none) else None

    def unexplained(self, reading: dict[Hashable, int]) -> int:
        """How many of the questions a whole reading leaves unexplained."""
        return sum(not (rows == [reading[slot] for slot in keys]).all(axis=1).any() for keys, rows in zip(self.keys, self.rows, strict=True))


def whole(frames: dict[Key, set[Hashable]], asks: dict[str, set[Fit]], tables: list[Table], stage: str = "last",
          share: Callable[[Key, Hashable], float] | None = None) -> None:
    """Keep, of what is left, the meanings of whole readings that leave the fewest answered questions
    unexplained. One such reading is taken as the best: of those leaving the fewest, the one whose meanings
    hold in the smallest share of arrangements (``share``, multiplied over the frames), and of those one
    that wants what must hold; a meaning that holds nearly anywhere explains by saying little. The bar is
    that fewest and two standard errors of it (on answers all explained, nothing more).

    At the ``last`` stage a frame keeps another meaning only if, the other frames as the best reading has
    them, it leaves no more unexplained than the bar: readings that say the same with the places renamed
    are not mixed. While there is ``more`` to read, every meaning is kept that some whole reading holds
    while leaving at most the most the count may be given that fewest (``upper``): a reading that bends
    to a wrong answer leaves fewer unexplained than the right one, and the right one must not go for
    that. Where that brings no further question within reach (``stuck``), every meaning is kept that some
    whole reading holds which leaves no more than the bar and says no less than the best (its share no
    greater): what the questions so far cannot tell apart stays open, what only says less goes. A search
    that is not ended within its steps keeps the meaning."""
    slots: dict[Hashable, list[Hashable]] = {**{key: sorted(kept, key=repr) for key, kept in frames.items()},
                                             **{("asks", asked): sorted(kept, reverse=True) for asked, kept in asks.items()}}
    looked: list[tuple[list[Hashable], list[tuple[Hashable, ...]]]] = []
    for keys, _, asked, found in tables:
        if found:
            looked.append(([*keys, ("asks", asked)], [(*given, fit) for given, fits in found for fit in sorted(fits & asks[asked])
                                                       if all(meaning in frames[key] for key, meaning in zip(keys, given, strict=True))]))
    if not looked:
        return
    search = _Search(slots, looked)
    least, best = len(looked), None
    try:
        while (found_ := search.reading(least if best is None else least - 1, steps=20000)) is not None:
            least, best = search.dead, found_
    except _Spent:
        pass
    if best is None:
        return
    bar, costs, under = least + band(least, len(looked)), None, inf
    if share is not None:
        costs = {slot: [(0.0 if choice[0] == "must" else 0.001) if slot[0] == "asks" else log(max(share(slot, choice), 1e-9))  # type: ignore[index,arg-type]
                        for choice in choices] for slot, choices in slots.items()}
        under = sum(costs[slot][number] for slot, number in best.items())
        try:
            while (found_ := search.reading(least, steps=20000, costs=costs, under=under - 1e-9)) is not None:
                under, best = search.cost, found_
        except _Spent:
            pass
    seen = set(best.items())
    for slot in search.order:
        kept = set()
        for number, choice in enumerate(slots[slot]):
            if (slot, number) not in seen:
                if stage == "last":
                    if search.unexplained({**best, slot: number}) > bar:
                        continue
                else:
                    try:
                        more = (search.reading(bar, (slot, number), costs=costs, under=under + 1e-9) if stage == "stuck" else
                                search.reading(max(bar, upper(least, len(looked))), (slot, number)))
                    except _Spent:
                        more = {slot: number}
                    if more is None:
                        continue
                    seen |= set(more.items())
            kept.add(choice)
        if slot in frames:
            frames[slot] = kept  # type: ignore[index]
        else:
            asks[slot[1]] = kept  # type: ignore[index,assignment]
