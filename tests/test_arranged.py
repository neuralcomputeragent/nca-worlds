"""Things laid out in a row or in groups, in made-up words: what the frames mean, and whether a question wants
what must hold or what could, are learned from answers."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations, permutations, product
from random import Random

from nca_worlds.layouts import groups, ranked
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


def housed(rng: Random) -> tuple[Question, str]:
    """Six things of two kinds in three groups, one of each kind to a group. The lines say of a thing its group
    ("kes", "tul", "nar"), of two things that they share one ("mel"), and of every two of a kind that they do not
    ("dov"); they settle the group of one thing, of which no line says it, and none of them can be left out.
    Asked: which group that thing is in."""
    placed = [(*one, *other) for one in permutations(range(3)) for other in permutations(range(3))]
    names = ["".join(rng.choice(SOUNDS) for _ in range(5)) for _ in range(6)]
    while True:
        at, asked = rng.choice(placed), rng.randrange(6)

        def left(clues: list[tuple[str, int, int]]) -> set[int]:
            return {model[asked] for model in placed if all(model[a] == b if word == "at" else model[a] == model[b] for word, a, b in clues)}

        clues: list[tuple[str, int, int]] = []
        while len(left(clues)) > 1:
            a = rng.randrange(6)
            b = rng.choice([b for b in range(6) if b // 3 != a // 3 and at[b] == at[a]])
            clue = ("at", a, at[a]) if rng.random() < 0.5 else ("same", a, b)
            if clue not in clues and clue[:2] != ("at", asked):
                clues.append(clue)
        rng.shuffle(clues)
        clues = [clue for n, clue in enumerate(clues) if len(left(clues[:n] + clues[n + 1:])) > 1]
        if len(clues) >= 2 and len(left(clues)) == 1:
            break
    lines = [" ".join(rng.sample(names, 6)),
             *(f"{names[a]} {('kes', 'tul', 'nar')[b]}" if word == "at" else f"{names[a]} mel {names[b]}" for word, a, b in clues),
             *(f"{names[a]} dov {names[b]}" for a, b in combinations(range(6), 2) if a // 3 == b // 3)]
    options = tuple(f"{names[asked]} {word}" for word in ("kes", "tul", "nar"))
    return (tuple(lines), "wug", options), options[at[asked]]


def test_three_groups_named_by_three_words_are_told_apart() -> None:
    """Calling the groups by each other's names answers every question alike. With one word held to a group, two
    of three groups can still change names, and beliefs kept word by word put "both words name one group"
    together from the two right readings: 20 of 60 on the first deal. Each word in turn held to the groups met
    so far, 60. On the second deal that left 36: a weaker meaning of one word, right in most questions, was
    still ahead when the learner stopped sharing credit; it goes on now while the answers are foretold better."""
    for seed in (6, 2):
        rng = Random(seed)
        read, shown, asked = [housed(rng) for _ in range(60)], [housed(rng) for _ in range(30)], [housed(rng) for _ in range(60)]
        reasoner = Reasoner(kept={})
        for one, _ in read + shown + asked:
            reasoner.read(one)
        reasoner.learn(shown)
        assert sum(reasoner.says(one) == answer for one, answer in asked) >= 58, seed


def dwelt(rng: Random, row: bool) -> tuple[Question, str]:
    """As ``housed``, but that no two of a kind share a group is said nowhere: a line says of each thing its
    kind ("zim", "qua") and no more. With ``row`` the groups stand in a row and a line may say of two things
    that the first's group is just before the other's ("lef") or somewhere before it ("sor")."""
    placed = [(*one, *other) for one in permutations(range(3)) for other in permutations(range(3))]
    names = ["".join(rng.choice(SOUNDS) for _ in range(5)) for _ in range(6)]
    holds = {"at": lambda model, a, b: model[a] == b, "same": lambda model, a, b: model[a] == model[b],
             "lef": lambda model, a, b: model[a] + 1 == model[b], "sor": lambda model, a, b: model[a] < model[b]}
    while True:
        at, asked = rng.choice(placed), rng.randrange(6)

        def left(clues: list[tuple[str, int, int]]) -> set[int]:
            return {model[asked] for model in placed if all(holds[word](model, a, b) for word, a, b in clues)}

        clues: list[tuple[str, int, int]] = []
        for _ in range(40):
            if len(left(clues)) == 1:
                break
            a, b = rng.sample(range(6), 2)
            word = rng.choice(("at", "same", "lef", "sor") if row else ("at", "same"))
            clue = ("at", a, at[a]) if word == "at" else (word, a, b)
            if clue not in clues and clue[:2] != ("at", asked) and holds[word](at, *clue[1:]) and (word != "same" or a // 3 != b // 3):
                clues.append(clue)
        rng.shuffle(clues)
        clues = [clue for n, clue in enumerate(clues) if len(left(clues[:n] + clues[n + 1:])) > 1]
        if len(clues) >= 2 and len(left(clues)) == 1:
            break
    words = {"same": "mel", "lef": "lef", "sor": "sor"}
    lines = [*(f"{names[a]} {('kes', 'tul', 'nar')[b]}" if word == "at" else f"{names[a]} {words[word]} {names[b]}" for word, a, b in clues),
             *(f"{names[thing]} {('zim', 'qua')[thing // 3]}" for thing in rng.sample(range(6), 6))]
    options = tuple(f"{names[asked]} {word}" for word in ("kes", "tul", "nar"))
    return (tuple(lines), "wug", options), options[at[asked]]


def taught(reasoner: Reasoner, read: list[tuple[Question, str]], shown: list[tuple[Question, str]], asked: list[tuple[Question, str]]) -> int:
    for one, _ in read + shown + asked:
        reasoner.read(one)
    reasoner.learn(shown)
    return sum(reasoner.says(one) == answer for one, answer in asked)


def test_a_rule_nobody_says_is_learned_as_what_a_word_for_a_kind_means() -> None:
    """One of each kind to a group, said in no line: the word for a kind comes to mean that the things it is
    said of are in groups all different, and the questions that follow only with that are answered. Every
    meaning is in some reading that explains each answered question, so the meanings are sifted by whole
    readings; and a word that names no group takes none when the groups' names are told apart."""
    rng = Random(4)
    read, shown, asked = ([dwelt(rng, False) for _ in range(count)] for count in (60, 30, 60))
    assert taught(Reasoner(kept={}), read, shown, asked) >= 58


def test_what_easy_questions_settle_brings_hard_ones_within_reach() -> None:
    """Groups in a row, with words for just before and somewhere before. A question shows too many words for
    all its readings to be looked at; beside answered questions with fewer words it is read once those have
    left its other words few meanings. Alone the hard questions are learned as well, from the few of them
    within reach: the whole readings leaving the fewest unexplained are sought exactly."""
    rng = Random(5)
    easy = [dwelt(rng, False) for _ in range(60)]
    read, shown, asked = ([dwelt(rng, True) for _ in range(count)] for count in (40, 30, 40))
    layouts = (groups(3), ranked(3))
    assert taught(Reasoner(kept={}, layouts=layouts), easy[:30] + read, easy[30:] + shown, asked) >= 38
    assert taught(Reasoner(kept={}, layouts=layouts), read, shown, asked) >= 38
