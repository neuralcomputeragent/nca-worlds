"""A sentence asking about two pairs at once, in made-up words: whether the one stands as the other does."""
from __future__ import annotations

from itertools import pairwise
from random import Random

from nca_worlds.reasoner import Question, Reasoner

SOUNDS = ("ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu", "ra", "se", "ti", "vo", "zu")


def deal(rng: Random) -> tuple[Question, str]:
    """Six things in a hidden order; lines say of neighbours which is higher ("zib") or lower ("zob"), one
    link left out one time in three. Asked: does the first pair stand as the second does? "mel" where both are
    told and alike, "dov" where both are told and not alike, "kes" where one is not told."""
    names = ["".join(rng.choice(SOUNDS) for _ in range(5)) for _ in range(6)]
    cut = rng.randrange(1, 5) if rng.randrange(3) == 0 else None
    lines = []
    for at, (high, low) in enumerate(pairwise(names)):
        if at != cut:
            lines.append(f"{high} zib {low}" if rng.randrange(2) else f"{low} zob {high}")
    rng.shuffle(lines)
    a, b, c, d = rng.sample(range(6), 4)

    def stands(one: int, other: int) -> bool | None:
        apart = cut is not None and min(one, other) <= cut < max(one, other)
        return None if apart else one < other

    first, second = stands(a, b), stands(c, d)
    answer = "kes" if first is None or second is None else "mel" if first == second else "dov"
    return (tuple(lines), f"wug {names[a]} {names[b]} wog {names[c]} {names[d]}", ("mel", "dov", "kes")), answer


def test_two_pairs_asked_about_at_once_are_read() -> None:
    rng = Random(3)
    taught = [deal(rng) for _ in range(40)]
    asked = [deal(rng) for _ in range(60)]
    reasoner = Reasoner(kept={})
    for one, _ in taught + asked:
        reasoner.read(one)
    reasoner.learn(taught)
    assert sum(reasoner.says(one) == answer for one, answer in asked) >= 55
