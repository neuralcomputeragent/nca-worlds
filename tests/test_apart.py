"""Frames that speak of different respects of the same things, in made-up words: one of them tells the answer."""
from __future__ import annotations

from random import Random

from nca_worlds.reasoner import Question, Reasoner

SOUNDS = ("ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu", "ra", "se", "ti", "vo", "zu")
WORDS = ("zib", "zob", "zub")


def deal(rng: Random, second: bool | None = None) -> tuple[Question, str]:
    """Two things and three respects: in the first two one thing has more of the one and the other of the
    other. A line for each respect says which has more, and the one with more in the last respect is the
    answer, the second thing named where ``second`` says so."""
    names = ["".join(rng.choice(SOUNDS) for _ in range(5)) for _ in range(2)]
    most = rng.randrange(2) if second is None else int(second)
    first = rng.randrange(2)
    more = (first, 1 - first, most)
    lines = [f"{names[at]} {word} {names[1 - at]}" for at, word in zip(more, WORDS, strict=True)]
    rng.shuffle(lines)
    return (tuple(lines), " ".join(names), (names[0], names[1])), names[most]


def test_the_respect_that_tells_the_answer_is_found_where_one_world_for_all_is_too_much_to_try() -> None:
    rng = Random(5)
    read = [deal(rng) for _ in range(120)]
    taught = [deal(rng, second=n < 7) for n in range(10)]
    asked = [deal(rng) for _ in range(60)]
    scores = []
    for apart in (True, False):
        reasoner = Reasoner(kept={}, most=200)
        if not apart:
            reasoner.apart = lambda frame: []  # type: ignore[method-assign]
        for one, _ in read + asked:
            reasoner.read(one)
        reasoner.learn(taught)
        scores.append(sum(reasoner.says(one) == answer for one, answer in asked))
    assert scores[0] >= 58 and scores[0] >= scores[1] + 10, scores
