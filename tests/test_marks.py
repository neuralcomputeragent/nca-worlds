"""The weigher: marks of an answer learned from answered questions, a family's own weights, and marks passed in."""
from __future__ import annotations

import random

from nca_worlds.marks import Question, Weigher

WORDS = ["zib", "zob", "zeb", "pim", "pon", "nar", "mel", "dov", "kes", "tul", "muk", "vas"]


def made(rng: random.Random, family: bool) -> tuple[Question, str]:
    """A question whose right answer is its longest, or, in the family that offers "wug wog", its shortest."""
    lines = (" ".join(rng.sample(WORDS, 4)),)
    sizes = rng.sample(range(1, 7), 3)
    options = [" ".join(rng.choices(WORDS, k=size)) for size in sizes]
    right = options[sizes.index(min(sizes) if family else max(sizes))]
    if family:
        options.append("wug wog")
    rng.shuffle(options)
    return (lines, "which", tuple(options)), right


def score(weigher: Weigher, asked: list[tuple[Question, str]]) -> int:
    return sum(weigher.says(question) == answer for question, answer in asked)


def test_length_is_learned() -> None:
    rng = random.Random(0)
    taught, asked = [made(rng, False) for _ in range(60)], [made(rng, False) for _ in range(60)]
    weigher = Weigher()
    assert weigher.says(asked[0][0]) is None
    weigher.learn(taught)
    assert score(weigher, asked) >= 57


def test_a_family_has_weights_of_its_own() -> None:
    rng = random.Random(1)
    taught = [made(rng, n % 4 == 0) for n in range(400)]
    asked = [made(rng, True) for _ in range(60)]
    scores = []
    for family in (100, 0):
        weigher = Weigher(family=family)
        weigher.learn(taught)
        scores.append(score(weigher, asked))
    assert scores[0] >= 54 and scores[0] >= scores[1] + 20


def test_marks_passed_in_are_weighed() -> None:
    rng = random.Random(2)
    key: dict[Question, str] = {}

    def more(question: Question) -> list[list[float]]:
        return [[float(option == key[question])] for option in question[2]]

    cases = []
    for _ in range(120):
        question, _ = made(rng, False)
        key[question] = rng.choice(question[2])
        cases.append((question, key[question]))
    weigher = Weigher(more=more)
    weigher.learn(cases[:60])
    assert score(weigher, cases[60:]) >= 58
    plain = Weigher()
    plain.learn(cases[:60])
    assert score(plain, cases[60:]) <= 40
