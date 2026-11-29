"""Things laid out in a row or in groups, in made-up words: what the frames mean, and whether a question wants
what must hold or what could, are learned from answers."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import permutations, product
from random import Random

from nca_worlds.reasoner import Question, Reasoner

SOUNDS = ("ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu", "ra", "se", "ti", "vo", "zu")
Model = Sequence[int]
Truth = Callable[[Model, tuple[int, ...]], bool]

ROW: dict[str, Truth] = {
    "zib": lambda at, of: at[of[0]] < at[of[1]],
    "zob": lambda at, of: at[of[1]] - at[of[0]] == 1,
    "zeb": lambda at, of: abs(at[of[0]] - at[of[1]]) == 1,
    "pim": lambda at, of: at[of[0]] == 0,
    "pon": lambda at, of: at[of[0]] == len(at) - 1,
    "nar": lambda at, of: at[of[0]] == 2,
}
GROUPS: dict[str, Truth] = {
    "mel": lambda at, of: at[of[0]] == at[of[1]],
    "dov": lambda at, of: at[of[0]] != at[of[1]],
    "kes": lambda at, of: at[of[0]] == 0,
    "tul": lambda at, of: at[of[0]] == 1,
}
TWO = {"zib", "zob", "zeb", "mel", "dov"}


COUNTS: dict[str, Callable[[int], bool]] = {"muk": lambda count: count == 1, "vas": lambda count: count >= 2}
Stated = tuple[str, tuple[int, ...], str, tuple[int, ...]]


def holds(words: dict[str, Truth], model: Model, one: Stated) -> bool:
    """A statement of one frame; or, with "sof", that where the first holds so does the second; or, with a
    word that counts, of how many of some things the frame of one thing holds."""
    kind, of, word, more = one
    if kind == "sof":
        return not words[word[:3]](model, of) or words[word[3:]](model, more)
    if kind in COUNTS:
        return COUNTS[kind](sum(words[word](model, (thing,)) for thing in of))
    return words[word](model, of)


def deal(rng: Random, words: dict[str, Truth], models: list[Model], size: int, rich: bool = False) -> tuple[Question, str]:
    """Some things placed one way: a line naming them all, and three lines true of how they are placed, in at
    most three of the frames; then "wug" asks which of four statements holds however the lines leave the
    things placed, or "wog" which holds some such way. Where ``rich``, some lines count ("muk": of exactly
    one of three things; "vas": of at least two) or join two statements ("sof ... lun ...": where the first
    holds, so does the second)."""
    names = ["".join(rng.choice(SOUNDS) for _ in range(5)) for _ in range(size)]
    ones = sorted(word for word in words if word not in TWO)
    while True:
        used = rng.sample(sorted(words), min(3, len(words)))
        if sum(word in TWO for word in used) > 2 or sum(word not in TWO for word in used) > 2:
            continue
        real = rng.choice(models)
        said: list[Stated] = [("", tuple(rng.sample(range(size), 2 if word in TWO else 1)), word, ()) for word in used for _ in range(8)]
        more: list[Stated] = []
        if rich:
            kind = rng.choice(["sof", *COUNTS])
            for _ in range(8):
                first, second = rng.choice(ones), rng.choice(ones)
                more.append(("sof", (rng.randrange(size),), first + second, (rng.randrange(size),)) if kind == "sof" else
                            (kind, tuple(rng.sample(range(size), 3)), first, ()))
        true = [one for one in said if holds(words, real, one)]
        deep = [one for one in more if holds(words, real, one)]
        if len(true) < 3 or (rich and not deep):
            continue
        lines = rng.sample(true, 2) + [rng.choice(deep)] if rich else rng.sample(true, 3)
        left = [model for model in models if all(holds(words, model, one) for one in lines)]
        held = {one: sum(holds(words, model, one) for model in left) for one in sorted(set(said) - set(lines))}
        must = rng.random() < 0.5
        right = [one for one, count in held.items() if (count == len(left) if must else count > 0)]
        wrong = [one for one, count in held.items() if (count < len(left) if must else count == 0)]
        if right and len(wrong) >= 3:
            break

    def say(one: Stated) -> str:
        kind, of, word, more = one
        if kind == "sof":
            return f"sof {names[of[0]]} {word[:3]} lun {names[more[0]]} {word[3:]}"
        if kind in COUNTS:
            return f"{kind} {' '.join(names[thing] for thing in of)} {word}"
        return f"{names[of[0]]} {word} {names[of[1]]}" if len(of) == 2 else f"{names[of[0]]} {word}"

    answer = rng.choice(right)
    options = [answer, *rng.sample(wrong, 3)]
    rng.shuffle(options)
    told = [" ".join(rng.sample(names, size)), *(say(one) for one in lines)]
    return (tuple(told), "wug" if must else "wog", tuple(say(one) for one in options)), say(answer)


def score(rng: Random, words: dict[str, Truth], models: list[Model], size: int, taught: int, rich: bool = False) -> int:
    read = [deal(rng, words, models, size, rich) for _ in range(60)]
    shown = [deal(rng, words, models, size, rich) for _ in range(taught)]
    asked = [deal(rng, words, models, size, rich) for _ in range(60)]
    reasoner = Reasoner(kept={})
    for one, _ in read + asked:
        reasoner.read(one)
    reasoner.learn(shown)
    return sum(reasoner.says(one) == answer for one, answer in asked)


def test_places_in_a_row_and_must_against_could_are_learned_from_answers() -> None:
    assert score(Random(1), ROW, list(permutations(range(5))), 5, 30) >= 58


def test_groups_and_must_against_could_are_learned_from_answers() -> None:
    assert score(Random(2), GROUPS, list(product(range(2), repeat=5)), 5, 30) >= 58


def test_words_that_count_and_words_that_join_are_learned_from_answers() -> None:
    assert score(Random(3), GROUPS, list(product(range(2), repeat=6)), 6, 60, rich=True) >= 57


def test_a_frame_never_answered_about_starts_from_what_its_words_meant_elsewhere() -> None:
    """Taught with plain frames; asked with every frame followed by a word more ("zib mo"), which changes
    nothing. The new frames are read from the questions asked alone: by their words they score well, and
    with the meaning of a frame made of nothing they do not."""
    def more(text: str) -> str:
        return " ".join(f"{word} mo" if word in ROW else word for word in text.split())

    scores = []
    for pieces in (True, False):
        rng = Random(4)
        models = list(permutations(range(5)))
        shown = [deal(rng, ROW, models, 5) for _ in range(40)]
        asked = []
        for _ in range(60):
            (lines, asking, options), answer = deal(rng, ROW, models, 5)
            asked.append((((lines[0], *(more(line) for line in lines[1:])), asking, tuple(more(option) for option in options)), more(answer)))
        reasoner = Reasoner(kept={})
        if not pieces:
            made = reasoner.made
            reasoner.made = lambda part: () if isinstance(part[0], tuple) else made(part)
            reasoner.learner = reasoner._learner()
        for one, _ in shown + asked:
            reasoner.read(one)
        reasoner.learn(shown)
        scores.append(sum(reasoner.says(one) == answer for one, answer in asked))
    assert scores[0] >= 48 and scores[0] >= scores[1] + 10, scores
