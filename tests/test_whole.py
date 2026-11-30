"""Whole readings sought among tables of explaining readings, some of them of answers that are wrong."""
from __future__ import annotations

from collections.abc import Hashable
from itertools import product
from random import Random

from nca_worlds.whole import FITS, Fit, Key, Table, upper, whole

MEANINGS = ("near", "far", "over", "under")
MUST: Fit = ("must", True)


def tabled(rng: Random, right: dict[Key, Hashable], wrong: int, count: int = 40) -> list[Table]:
    """Questions of two or three frames each. A question answered rightly is explained by the right
    reading of its frames and by a few others; one answered wrongly by a few others only."""
    tables: list[Table] = []
    for number in range(count):
        keys = sorted(rng.sample(sorted(right), rng.choice((2, 3))))
        every = list(product(MEANINGS, repeat=len(keys)))
        mine = tuple(right[key] for key in keys)
        found = set(rng.sample([row for row in every if row != mine], 3))
        if number >= wrong:
            found.add(mine)
        tables.append((keys, [set(MEANINGS) for _ in keys], "asks", [(row, frozenset({MUST})) for row in sorted(found)]))
    rng.shuffle(tables)
    return tables


def test_the_reading_leaving_the_fewest_unexplained_is_found_under_answers_that_are_wrong() -> None:
    for seed in range(20):
        rng = Random(seed)
        right: dict[Key, Hashable] = {(1, f"frame{number}"): rng.choice(MEANINGS) for number in range(6)}
        tables = tabled(rng, right, wrong=4)
        frames: dict[Key, set[Hashable]] = {key: set(MEANINGS) for key in right}
        asks = {"asks": set(FITS)}
        whole(frames, asks, tables, "more")
        assert all(right[key] in kept for key, kept in frames.items())
        whole(frames, asks, tables, "last")
        assert frames == {key: {meaning} for key, meaning in right.items()} and asks == {"asks": {MUST}}


def test_of_readings_that_explain_alike_the_one_that_says_most_is_the_best() -> None:
    """Two meanings of a frame explain every question alike; the one holding in the smaller share of
    arrangements is taken, and the other is kept beside it, for nothing tells them apart."""
    keys: list[Key] = [(1, "frame0"), (1, "frame1")]
    rows = [(("near", "over"), frozenset({MUST})), (("far", "over"), frozenset({MUST}))]
    tables: list[Table] = [(keys, [set(MEANINGS), set(MEANINGS)], "asks", list(rows)) for _ in range(5)]
    frames: dict[Key, set[Hashable]] = {key: set(MEANINGS) for key in keys}
    whole(frames, {"asks": set(FITS)}, tables, "stuck", lambda key, meaning: 0.5 if meaning == "far" else 0.25)
    assert frames == {keys[0]: {"near"}, keys[1]: {"over"}}
    frames = {key: set(MEANINGS) for key in keys}
    whole(frames, {"asks": set(FITS)}, tables, "last", lambda key, meaning: 0.5 if meaning == "far" else 0.25)
    assert frames == {keys[0]: {"near", "far"}, keys[1]: {"over"}}


def test_the_most_a_count_may_be_is_a_few_at_nothing_and_near_the_count_when_it_is_large() -> None:
    assert 2.5 < upper(0, 30) < 4 and 3.5 < upper(0, 1000) < 4.1
    assert 50 < upper(40, 400) < 56
