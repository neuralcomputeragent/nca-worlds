"""Worlds nobody wrote: every yes-or-no relation on a few values, kept once for each way of reasoning it gives.

A relation on two or three values is a table of which pairs it holds of. Two tables give the reasoner the same
thing when their kinds of pair, what turning a pair does to its kind, what two kinds in a row allow and what a
frame may mean are the same up to the names of the kinds; one of each such family is kept.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cache
from itertools import permutations, product

from .worlds import World


def table(size: int, bits: int) -> World:
    """The world of ``size`` values and the one relation holding of the pairs whose bits are set."""
    held = {pair for n, pair in enumerate(product(range(size), repeat=2)) if bits >> n & 1}
    return World(f"v{size}r{bits}", list(range(size)), {"r": lambda a, b: (a, b) in held})


def shape(world: World) -> tuple[object, ...]:
    """What a world gives the reasoner, the same for two worlds that differ only in the names of their kinds."""
    size = len(world.kinds)
    best: tuple[object, ...] | None = None
    for order in permutations(range(size)):
        back = [order.index(n) for n in range(size)]

        def move(mask: int, order: tuple[int, ...] = order) -> int:
            return sum(1 << order[n] for n in range(size) if mask >> n & 1)

        pair = tuple(tuple(move(world.pair[back[a]][back[b]]) for b in range(size)) for a in range(size))
        turn = tuple(move(world.turn[1 << back[a]]) for a in range(size))
        key = (size, pair, turn, tuple(sorted(move(mask) for mask in world.meanings.values())))
        if best is None or key < best:
            best = key
    assert best is not None
    return best


def found(sizes: tuple[int, ...] = (2, 3), known: tuple[World, ...] = ()) -> dict[str, World]:
    """One world for each way of reasoning that a relation on so many values gives, a relation that holds of
    every pair alike left out; a way already given by one of the worlds ``known`` is left to that world."""
    seen = {shape(world) for world in known}
    kept: dict[str, World] = {}
    for size in sizes:
        for bits in range(1 << size * size):
            world = table(size, bits)
            if len(world.kinds) > 1 and shape(world) not in seen:
                seen.add(shape(world))
                kept[world.name] = world
    return kept


def row(size: int) -> World:
    """Places in a row: one before another or not, and each distance from one to another a relation of its own.
    The kinds of pair are the distances, and two in a row add."""
    steps = {f"by{step}": (lambda a, b, step=step: b - a == step) for step in range(size)}
    return World(f"row{size}", list(range(size)), {"before": lambda a, b: a < b, **steps})  # type: ignore[operator, dict-item]


@cache
def bound(size: int = 5) -> dict[str, World]:
    """Worlds of two marks set side by side ``size`` times and bound together: a value is a mark in each place,
    and a relation holds of two values when one relation of two marks holds in every place. One world for each
    one and each two of the relations of two marks, a relation and the same turned round counted once and the
    two that hold of all pairs or of none left out. (A value is as well the group of the places marked.)"""
    tables = sorted({min(bits, sum(1 << n for n, (a, b) in enumerate(product(range(2), repeat=2)) if bits >> (2 * b + a) & 1))
                     for bits in range(1, 15)})
    values = list(product(range(2), repeat=size))

    def held(bits: int) -> Callable[[tuple[int, ...], tuple[int, ...]], bool]:
        return lambda a, b: all(bits >> (2 * x + y) & 1 for x, y in zip(a, b, strict=True))

    out = {}
    for n, first in enumerate(tables):
        for second in [None, *tables[n + 1:]]:
            relations = {f"all{first}": held(first)} | ({} if second is None else {f"all{second}": held(second)})
            world = World(f"bound{size}x{first}" + ("" if second is None else f"x{second}"), values, relations)  # type: ignore[arg-type]
            if len(world.kinds) > 1:
                out[world.name] = world
    return out
