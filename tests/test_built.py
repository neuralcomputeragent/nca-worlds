"""Worlds built from worlds and statements joined, on made-up sentences: no puzzle of any published set is here."""
from __future__ import annotations

from random import Random

from nca_worlds.beside import axes, on
from nca_worlds.found import bound, row
from nca_worlds.joined import Joins, Leaf, Node, Truth, parse
from nca_worlds.reasoner import Question, Reasoner

SOUNDS = ("ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu", "ra", "se", "ti", "vo", "zu")
STEPS = {"zib": (0, 1), "zob": (0, -1), "mer": (1, 0), "mur": (-1, 0)}


def names(rng: Random, count: int) -> list[str]:
    out: list[str] = []
    while len(out) < count:
        made = "".join(rng.choice(SOUNDS) for _ in range(3))
        if made not in out:
            out.append(made)
    return out


def side(dx: int, dy: int) -> str:
    said = [word for word, (x, y) in STEPS.items() if (x and x * dx > 0) or (y and y * dy > 0)]
    return " and ".join(said) if said else "same spot"


def placed(rng: Random) -> tuple[Question, str]:
    """Five things, each one step from one before it along one or both of two axes; asked on which side one
    lies of another, however far."""
    things = names(rng, 5)
    at = {things[0]: (0, 0)}
    lines = []
    for thing in things[1:]:
        base = rng.choice(list(at))
        dx, dy = rng.choice([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y])
        at[thing] = (at[base][0] + dx, at[base][1] + dy)
        lines.append(f"{thing} lies {side(dx, dy)} of {base}")
    a, b = rng.sample(things, 2)
    options = tuple(side(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1))
    return (tuple(lines), f"where lies {a} seen from {b}", options), side(at[a][0] - at[b][0], at[a][1] - at[b][1])


def joined(rng: Random) -> tuple[Question, str]:
    """Two rows of three things told in full; asked whether two statements, one of each row, hold together
    (``plus``) or at least one of them (``else``)."""
    things = names(rng, 6)
    lines = []
    for row_ in (things[:3], things[3:]):
        lines += [f"{row_[0]} tops {row_[1]}", f"{row_[1]} tops {row_[2]}", f"{row_[0]} tops {row_[2]}"]
    rng.shuffle(lines)
    first, second = rng.sample(things[:3], 2), rng.sample(things[3:], 2)
    truths = [things.index(first[0]) < things.index(first[1]), things.index(second[0]) < things.index(second[1])]
    word = rng.choice(["plus", "else"])
    whole = all(truths) if word == "plus" else any(truths)
    asked = f"what of ({first[0]} tops {first[1]}) {word} ({second[0]} tops {second[1]})"
    return (tuple(lines), asked, ("holds", "fails", "open")), "holds" if whole else "fails"


def test_words_joined_by_rivalry_share_an_axis() -> None:
    frames = [f"_ lies {side(x, y)} of _" for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]
    found = axes(frames)
    assert ("mer", "mur", "") in found and ("zib", "zob", "") in found
    assert on(("zib", "zob", ""), "zob and mer") == "zob" and on(("zib", "zob", ""), "mer") == ""


def test_a_row_adds_distances_and_bound_marks_hold_the_groups() -> None:
    world = row(4)
    one, two = world.meanings["by1", False, True], world.meanings["by2", False, True]
    allowed = world.allowed([("a", one, "b"), ("b", one, "c")], ("a", "c"))
    assert allowed is not None and world.said(allowed, two) and world.denied(allowed, one)
    assert len(bound(3)) == 55


def test_places_are_read_by_the_axes_of_their_words_and_answered() -> None:
    rng, reasoner = Random(7), Reasoner(kept={})
    held = [placed(rng) for _ in range(30)]
    for asked, _ in held:
        reasoner.read(asked)
    reasoner.learn([placed(rng) for _ in range(20)])
    assert sum(reasoner.says(asked) == answer for asked, answer in held) >= 27


def test_one_answered_question_whose_lines_cannot_hold_costs_every_reading_alike() -> None:
    """As above, but one of the twenty answered questions says of two things that each lies ``mer`` of the
    other: its lines hold under no reading. The places are read all the same."""
    rng, reasoner = Random(7), Reasoner(kept={})
    held = [placed(rng) for _ in range(30)]
    for asked, _ in held:
        reasoner.read(asked)
    taught = [placed(rng) for _ in range(20)]
    (lines, asked, options), answer = taught[3]
    first, second = lines[0].split()[0], lines[0].split()[-1]
    taught[3] = ((f"{first} lies mer of {second}", f"{second} lies mer of {first}", *lines[1:]), asked, options), answer
    reasoner.learn(taught)
    assert sum(reasoner.says(asked) == answer for asked, answer in held) >= 27


def test_a_sentence_asking_is_parted_at_its_brackets() -> None:
    def thing(word: str) -> bool:
        return word in ("a", "b", "c", "d")

    tree = parse("what of ((a tops b) plus (c tops d)) else (a tops d)", thing, ["_ tops _"])
    assert tree == ("what of _ else _", (("_ plus _", (("a", "_ tops _", "b"), ("c", "_ tops _", "d"))), ("a", "_ tops _", "d")))
    assert parse("does a top b", thing, ["_ tops _"]) is None


def test_what_joining_words_do_is_learned_from_answers() -> None:
    rng, reasoner = Random(8), Reasoner()
    held = [joined(rng) for _ in range(40)]
    for asked, _ in held:
        reasoner.read(asked)
    reasoner.learn([joined(rng) for _ in range(30)])
    assert sum(reasoner.says(asked) == answer for asked, answer in held) >= 36


def test_the_joinings_of_a_place_are_fitted_apart_from_those_of_another() -> None:
    """Taught as above, beside a second place whose sentences asking are bracketed too and share no word with
    the first's. Fitted place by place, the first place's joinings are named as when it is taught alone
    (the words its sentences share left out) and answered as well; fitted as one place they are not."""
    rng = Random(8)
    held, taught = [joined(rng) for _ in range(40)], [joined(rng) for _ in range(30)]
    other: list[tuple[Question, str]] = []
    for _ in range(30):
        (lines, _, _), _ = joined(rng)
        first, second = lines[0].split()[0], lines[0].split()[-1]
        other.append(((lines, f"mark ({first} tops {second}) well", ("aye", "nay")), "aye"))
    names = []
    for here, there, beside in (("rows", "marks", True), (None, None, True), (None, None, False)):
        reasoner = Reasoner()
        for asked, _ in held:
            reasoner.read(asked, here)
        if beside:
            reasoner.learn(other, there)
        reasoner.learn(taught, here)
        names.append(set(reasoner.joins[here].sizes))
        assert here is None and beside or sum(reasoner.says(asked) == answer for asked, answer in held) >= 36
    assert names[0] == names[2] != names[1]


def twice(rng: Random, n: int) -> tuple[Node, dict[Leaf, Truth], str]:
    """Three statements joined twice in made-up words, with the truth of each and the answer: a joining holds
    where both its parts do (``plus``) or where at least one does (``else``)."""
    leaves: list[Leaf] = [(f"a{n}{k}", "_ tops _", f"b{n}{k}") for k in range(3)]
    truths: dict[Leaf, Truth] = {leaf: rng.random() < 0.5 for leaf in leaves}
    inner, outer = rng.choice(["else", "plus"]), rng.choice(["else", "plus"])
    first = (truths[leaves[0]] and truths[leaves[1]]) if inner == "plus" else (truths[leaves[0]] or truths[leaves[1]])
    whole = (first and truths[leaves[2]]) if outer == "plus" else (first or truths[leaves[2]])
    return (f"what of _ {outer} _", ((f"_ {inner} _", (leaves[0], leaves[1])), leaves[2])), truths, "holds" if whole else "fails"


def test_the_assignments_that_fit_few_answers_equally_answer_together() -> None:
    """Six answers leave many ways the two joinings may be meant. The answer most of those give is right
    oftener than the answer of the one found first, over twenty draws of forty questions."""
    totals = [0, 0]
    for seed in range(20):
        rng = Random(seed)
        made = [twice(rng, n) for n in range(46)]
        for at, most in enumerate((1 << 16, 0)):
            joins = Joins(most=most)
            joins.fit([(tree, lambda mode, truths=truths: truths.__getitem__, answer) for tree, truths, answer in made[:6]])
            totals[at] += sum(joins.says(tree, lambda mode, truths=truths: truths.__getitem__) == answer for tree, truths, answer in made[6:])
    assert totals[0] >= 620 and totals[0] >= totals[1] + 30, totals
