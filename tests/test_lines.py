"""Lines that join two statements, in made-up words: what the joining means is learned from answers."""
from __future__ import annotations

from itertools import combinations
from random import Random

from nca_worlds.reasoner import Question, Reasoner

SOUNDS = ("ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu", "ra", "se", "ti", "vo", "zu")
Pair = tuple[str, str]


def say(rng: Random, high: str, low: str) -> str:
    return f"{high} tops {low}" if rng.random() < 0.5 else f"{low} trails {high}"


def follows(names: list[str], gap: int, rules: list[tuple[Pair, Pair]], asked: Pair) -> str:
    """The things above the gap stand in a strict row, and those below; a rule says that where its first pair
    is higher over lower, so is its second. What holds of the pair asked in every weak order allowed."""
    seen = set()
    upper, lower = names[:gap + 1], names[gap + 1:]
    for first in combinations(range(len(names)), len(upper)):
        for second in combinations(range(len(names)), len(lower)):
            at = {**dict(zip(upper, reversed(first), strict=True)), **dict(zip(lower, reversed(second), strict=True))}
            if all(not at[a] > at[b] or at[c] > at[d] for (a, b), (c, d) in rules):
                seen.add(at[asked[0]] > at[asked[1]])
    return "yes" if seen == {True} else "no" if seen == {False} else "cannot be told"


def deal(rng: Random) -> tuple[Question, str]:
    """A row of things with one neighbouring pair left unsaid; two times in three a line joins two statements,
    and what it lets follow of the unsaid pair depends on whether its first holds. One question in four asks
    of any two things, so some answers need no such line."""
    size = rng.randint(6, 8)
    names = ["".join(rng.choice(SOUNDS) for _ in range(5)) for _ in range(size)]
    gap = rng.randrange(size - 1)
    said = [(names[n], names[n + 1]) for n in range(size - 1) if n != gap]
    far = [(names[i], names[j]) for i in range(size) for j in range(i + 2, size) if (i <= gap) == (j <= gap)]
    link = (names[gap], names[gap + 1])
    rules: list[tuple[Pair, Pair]] = []
    if rng.random() < 0.67:
        known = rng.choice(far)
        rules.append(((known, link), (known[::-1], link), (link[::-1], known[::-1]))[rng.randrange(3)])
    lines = [say(rng, a, b) for a, b in said + rng.sample(far, min(3, len(far)))]
    lines += [f"if {say(rng, *first)} then {say(rng, *second)}" for first, second in rules]
    rng.shuffle(lines)
    i, j = rng.randrange(gap + 1), rng.randrange(gap + 1, size)
    if rng.random() < 0.25:
        i, j = sorted(rng.sample(range(size), 2))
    pair = (names[i], names[j]) if rng.random() < 0.5 else (names[j], names[i])
    return (tuple(lines), f"does {pair[0]} top {pair[1]}", ("yes", "no", "cannot be told")), follows(names, gap, rules, pair)


def test_what_a_line_joining_two_statements_means_is_learned_from_answers() -> None:
    rng = Random(3)
    read = [deal(rng) for _ in range(200)]
    taught = [deal(rng) for _ in range(40)]
    asked = [deal(rng) for _ in range(60)]
    scores = []
    for reads in (True, False):
        reasoner = Reasoner(kept={})
        if not reads:
            reasoner.plain = lambda: set()  # type: ignore[method-assign]
        for one, _ in read + asked:
            reasoner.read(one)
        reasoner.learn(taught)
        scores.append(sum(reasoner.says(one) == answer for one, answer in asked))
    assert scores[0] >= 56 and scores[0] >= scores[1] + 12, scores
    parts = dict(reasoner_parts(read, taught))
    assert parts[("if _ then _", 0b1101),] >= max(parts.values()) - 1e-9, "no joining is believed more; the answers do not tell it from holding both ways"


def reasoner_parts(read: list[tuple[Question, str]], taught: list[tuple[Question, str]]) -> list[tuple[object, float]]:
    """Each joining met, with the belief in it by its credit."""
    reasoner = Reasoner(kept={})
    for one, _ in read:
        reasoner.read(one)
    reasoner.learn(taught)
    return [(part[1], reasoner.learner.share(part)) for part in reasoner.learner.kinds["joins"]]
