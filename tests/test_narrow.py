"""What tests leave of things' places, found by narrowing, against the table of every arrangement."""
from __future__ import annotations

from collections.abc import Callable
from itertools import product
from random import Random

import numpy as np

from nca_worlds.laid import Laid, _Seen
from nca_worlds.layouts import APART, ranked
from nca_worlds.narrow import Narrowing, Test

PAIRS: tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], ...] = (
    lambda a, b: a < b, lambda a, b: a == b, lambda a, b: a != b, lambda a, b: abs(a - b) == 1, lambda a, b: b - a == 1)


def made(rng: Random, size: int, places: int) -> Test:
    """A test of two things, of one, or of several, with nothing said of what it is."""
    kind = rng.random()
    if kind < 0.6:
        a, b = rng.sample(range(size), 2)
        holds = rng.choice(PAIRS)
        return tuple(sorted((a, b))), lambda rows: holds(rows[:, a].astype(int), rows[:, b].astype(int))
    if kind < 0.8:
        a, place = rng.randrange(size), rng.randrange(places)
        return (a,), lambda rows: rows[:, a] == place
    scope = rng.sample(range(size), min(size, rng.choice((3, 3, 6))))
    a, b, c = scope[:3]
    return tuple(sorted(scope)), lambda rows: (rows[:, a] != rows[:, b]) | (rows[:, c] == 0)


def test_a_few_arrangements_found_by_narrowing_say_what_every_arrangement_left_says() -> None:
    rng = Random(3)
    for _ in range(400):
        size, places = rng.randint(3, 6), rng.randint(2, 5)
        lines = [made(rng, size, places) for _ in range(rng.randint(1, 8))]
        asks = [made(rng, size, places) for _ in range(4)]
        every = np.array(list(product(range(places), repeat=size)), dtype=np.int8)
        left = np.ones(len(every), dtype=bool)
        for _, holds in lines:
            left &= holds(every)
        found = Narrowing(size, places, reach=rng.choice((30, 4096))).witnesses(lines, asks, tries=10 ** 6)
        assert found is not None and (len(found) == 0) == (not left.any())
        for _, holds in lines:
            assert holds(found).all()
        for _, holds in asks:
            if left.any():
                assert holds(found).all() == holds(every)[left].all() and holds(found).any() == holds(every)[left].any()


def test_a_search_that_is_not_settled_within_its_tries_says_so() -> None:
    size, places = 12, 4
    apart: list[Test] = [((a, b), lambda rows, a=a, b=b: rows[:, a] != rows[:, b]) for a in range(size) for b in range(a + 1, size)]  # type: ignore[misc]
    assert Narrowing(size, places).witnesses(apart, [], tries=3) is None


def test_more_houses_than_any_table_holds_are_answered_from_what_the_lines_leave() -> None:
    """Six places and four kinds of six things: 6 to the 24th arrangements. The lines place one kind and tie
    another to it; what must hold of a thing of the second kind follows, and of a third kind nothing does."""
    first = [f"a{n}" for n in range(6)]
    second = [f"b{n}" for n in range(6)]
    third = [f"c{n}" for n in range(6)]
    lines = [((thing,), "_ kind1") for thing in first] + [((thing,), "_ kind2") for thing in second] + [((thing,), "_ kind3") for thing in third]
    lines += [((first[n],), f"_ at{n}") for n in range(5)] + [((first[n], second[n]), "_ with _") for n in range(6)]
    options = tuple((f"{second[5]} at{n}", ((second[5],), f"_ at{n}")) for n in range(6))
    case = Laid(tuple(lines), "where", options, tuple(sorted(first + second + third)))
    seen = _Seen(case, ranked(6))
    assert seen.models is None and seen.narrow
    meant = {(1, "_ kind1"): APART, (1, "_ kind2"): APART, (1, "_ kind3"): APART, (2, "_ with _"): "same"}
    meant |= {(1, f"_ at{n}"): ("in", n) for n in range(6)}
    found = seen.shown(case, meant, 400)
    assert found is not None and found[0]
    must = [option for option, held in found[1].items() if held == found[0]]
    assert must == [f"{second[5]} at5"]
    loose = Laid(case.lines, "where", tuple((f"{third[0]} at{n}", ((third[0],), f"_ at{n}")) for n in range(6)), case.things)
    free = _Seen(loose, ranked(6)).shown(loose, meant, 400)
    assert free is not None and all(0 < held < free[0] for held in free[1].values())
