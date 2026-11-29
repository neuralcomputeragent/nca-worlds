"""How well a reading foretells the answers given so far.

A reading tells by what follows under it, by what its echo says of one frame, or by what it says of every frame
together: each way of writing an answer shows a mark of each kind. A mark's chance is how often, in the other
questions, it was the right answer's among the times it was shown, one of each counted beforehand; an answer's
is the product of its marks' chances over the sum for every answer offered.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from math import log, prod

from nca.learning.signs import Way


def foretells(told: Sequence[tuple[Iterable[tuple[Way, Hashable]], str, int]]) -> float:
    """The log of the chance a reading gives the answers of answered questions, each from the others, by
    the one way of telling that does best. For each question: the ways the reading gives for it, its
    answer, and how many answers were offered."""
    shows: list[tuple[dict[Hashable, dict[str, list[Hashable]]], str, int]] = []
    for ways, answer, offered in told:
        marks: dict[Hashable, dict[str, list[Hashable]]] = {}
        for way, option in ways:
            if isinstance(option, str):
                echo = way[2]
                kind = echo[0] if echo[0] == "echo" or echo[1] is None else (echo[0], echo[1][0])  # type: ignore[index]
                marks.setdefault("follows", {}).setdefault(option, []).append(way[1][1][1:])  # type: ignore[index]
                marks.setdefault(kind, {}).setdefault(option, []).append(echo)
                if kind != echo[0]:
                    marks.setdefault(echo[0], {}).setdefault(option, []).append(echo)
        shows.append((marks, answer, offered))
    best = None
    for kind in {kind for marks, _, _ in shows for kind in marks}:
        right: Counter[Hashable] = Counter()
        met: Counter[Hashable] = Counter()
        for marks, answer, _ in shows:
            for option, mine in marks.get(kind, {}).items():
                met.update(mine)
                if option == answer:
                    right.update(mine)
        total = 0.0
        for marks, answer, offered in shows:
            mine = marks.get(kind, {})
            if answer not in mine:
                total -= log(offered)
                continue
            own = Counter(mark for one in mine.values() for mark in one)
            held = Counter(mine[answer])
            chance = {option: prod((right[mark] - held[mark] * (option == answer) + 1) / (met[mark] - own[mark] + 2) for mark in one)
                      for option, one in mine.items()}
            total += log(chance[answer] / sum(chance.values()))
        best = total if best is None else max(best, total)
    return -log(2) * len(shows) if best is None else best
