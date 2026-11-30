"""Ways of placing things: a row, groups, groups in a row, things chosen or left out.

A layout gives every arrangement of so many things and what a frame of one thing or of two may mean in it.
Nothing here knows what any word says.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from functools import cache
from itertools import permutations, product
from math import perm, prod
from typing import NamedTuple

import numpy as np

Places = Callable[[np.ndarray, np.ndarray], np.ndarray]
Place = Callable[[np.ndarray], np.ndarray]


class Layout(NamedTuple):
    """A way of placing things: its name, the arrangements of so many things (a row for each arrangement, a
    thing's place in each column) or ``None`` where they are too many, what a frame of two things may mean,
    what a frame of one thing may mean among so many things, and, for a meaning among so many things, the
    meanings it becomes when the places are renamed in a way that leaves the layout as it was (a row read
    from the other end, the groups called by each other's names). Last, where a list of things can show an
    arrangement, the places it shows: given the list and every thing there is, a place for each thing
    placed, or ``None`` where this list shows none. And, where a meaning of one thing sets things apart
    (``APART``), the arrangements of so many things in which the things of each given class are in places
    all different, or ``None`` where even those are too many. Layouts of one ``family`` differ only in
    how many places they have: what a frame means in one it may mean in the next. ``places`` is how many
    places a thing may be in, each thing by itself, where that is so: then what statements leave can be
    found by narrowing without the arrangements being built."""

    name: str
    models: Callable[[int], np.ndarray | None]
    two: dict[Hashable, Places]
    one: Callable[[int], dict[Hashable, Place]]
    renamed: Callable[[Hashable, int], Sequence[Hashable]]
    listed: Callable[[Sequence[str], Sequence[str]], dict[str, int] | None] | None = None
    parted: Callable[[int, Sequence[Sequence[int]]], np.ndarray | None] | None = None
    family: str = ""
    places: int = 0


APART = "apart"


def _parted(count: int, most: int) -> Callable[[int, Sequence[Sequence[int]]], np.ndarray | None]:
    """The arrangements in ``count`` groups with the things of each class in groups all different."""
    def parted(size: int, classes: Sequence[Sequence[int]]) -> np.ndarray | None:
        classed = {thing for one in classes for thing in one}
        free = [thing for thing in range(size) if thing not in classed]
        if any(len(one) > count for one in classes):
            return np.zeros((0, size), dtype=np.int8)
        if count ** len(free) * prod(perm(count, len(one)) for one in classes) > 3 ** most:
            return None
        columns = [*classes, *([thing] for thing in free)]
        blocks = [np.array(list(permutations(range(count), len(one))), dtype=np.int8) for one in classes]
        blocks += [np.arange(count, dtype=np.int8)[:, None] for _ in free]
        out = np.zeros((prod(len(block) for block in blocks), size), dtype=np.int8)
        repeat, tile = len(out), 1
        for block, things in zip(blocks, columns, strict=True):
            repeat //= len(block)
            out[:, list(things)] = np.tile(np.repeat(block, repeat, axis=0), (tile, 1))
            tile *= len(block)
        return out

    return parted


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
    group, or, where there are more than two groups, not in it; or apart, in a group with none of the other
    things the question says the same of."""
    def one(size: int) -> dict[Hashable, Place]:
        out: dict[Hashable, Place] = {}
        for group in range(count):
            out["in", group] = lambda a, group=group: a == group
            if count > 2:
                out["not in", group] = lambda a, group=group: a != group
        out[APART] = lambda a: np.ones(len(a), dtype=bool)
        return out

    def renamed(meaning: Hashable, size: int) -> Sequence[Hashable]:
        return [(meaning[0], group) for group in range(count) if group != meaning[1]] if isinstance(meaning, tuple) else ()

    return Layout(f"groups{count}", lambda size: _sorted(size, count) if count ** size <= 3 ** most else None,
                  {"same": lambda a, b: a == b, "other": lambda a, b: a != b}, one, renamed, None, _parted(count, most + 4), "groups", count)


@cache
def ranked(count: int, most: int = 9) -> Layout:
    """So many groups in a row, any number of things in each. Two things: in the same group or not, one's
    group before the other's, just before it, or beside it. One thing: in this group or not in it, or apart
    (``groups``). The row read from the other end is the renaming that leaves the layout as it was."""
    two: dict[Hashable, Places] = {
        "same": lambda a, b: a == b, "other": lambda a, b: a != b, "before": lambda a, b: a < b, "after": lambda a, b: a > b,
        "next": lambda a, b: b - a == 1, "prior": lambda a, b: a - b == 1, "beside": lambda a, b: abs(a - b) == 1,
    }
    other = {"before": "after", "after": "before", "next": "prior", "prior": "next"}

    def one(size: int) -> dict[Hashable, Place]:
        out: dict[Hashable, Place] = {}
        for group in range(count):
            out["in", group] = lambda a, group=group: a == group
            out["not in", group] = lambda a, group=group: a != group
        out[APART] = lambda a: np.ones(len(a), dtype=bool)
        return out

    def renamed(meaning: Hashable, size: int) -> Sequence[Hashable]:
        if isinstance(meaning, tuple):
            return () if 2 * meaning[1] == count - 1 else ((meaning[0], count - 1 - meaning[1]),)
        return (other[meaning],) if meaning in other else ()

    return Layout(f"ranked{count}", lambda size: _sorted(size, count) if count ** size <= 3 ** most else None, two, one, renamed, None, _parted(count, most + 4), "ranked", count)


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
