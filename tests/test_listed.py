"""Answers that list the things, in made-up words: each line is a case of its own, tested against every answer;
what its frame means is learned from answers, and the lines of a question are taken to hold together."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import permutations
from random import Random

from nca_worlds.arranged import groups, row
from nca_worlds.listed import lines, listed, tells, ways
from nca_worlds.reasoner import Question, Reasoner

SOUNDS = ("ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu", "ra", "se", "ti", "vo", "zu")
Truth = Callable[[Sequence[str], Sequence[str]], bool]
FRAMES: dict[str, tuple[int, Truth]] = {
    "zib": (2, lambda order, of: order.index(of[0]) < order.index(of[1])),
    "vok": (2, lambda order, of: order.index(of[0]) > order.index(of[1])),
    "dap": (2, lambda order, of: order.index(of[1]) - order.index(of[0]) == 1),
    "kel": (1, lambda order, of: order.index(of[0]) == 0),
    "nim": (1, lambda order, of: order.index(of[0]) == len(order) - 1),
}


def dealt(rng: Random, fails: bool = False, more: str = "") -> tuple[Question, str]:
    """Five things in a hidden order and three lines true of it. "wug lom" offers four orders of which only
    the hidden one keeps every line; with ``fails``, "wug nar" offers four of which only one fails a line.
    ``more`` is a word put into every frame that changes nothing."""
    names: list[str] = []
    while len(names) < 5:
        name = "".join(rng.choice(SOUNDS) for _ in range(4))
        if name not in names:
            names.append(name)
    orders = list(permutations(names))
    while True:
        hidden = rng.choice(orders)
        said = [(frame, tuple(rng.sample(names, count))) for frame, (count, _) in FRAMES.items() for _ in range(6)]
        true = sorted({one for one in said if FRAMES[one[0]][1](hidden, one[1])})
        if len(true) < 3:
            continue
        lines = rng.sample(true, 3)
        keep = [order for order in orders if all(FRAMES[frame][1](order, of) for frame, of in lines)]
        lose = [order for order in orders if order not in keep]
        if len(keep) >= 3 and len(lose) >= 3:
            break
    offered = [*rng.sample(keep, 3), rng.choice(lose)] if fails else [hidden, *rng.sample(lose, 3)]
    answer = ", ".join(offered[-1] if fails else offered[0])
    rng.shuffle(offered)
    text = tuple(" ".join((of[0], frame, *((more,) if more else ()), *of[1:])) for frame, of in lines)
    return (text, "wug nar" if fails else "wug lom", tuple(", ".join(order) for order in offered)), answer


def test_a_question_whose_answers_are_lists_is_its_lines_about_the_things_listed() -> None:
    question = (("Mo Dil stands before Ka", "the red one is last", "Ka and Zu and Pem meet"), "If Zu is first, which holds",
                ("Mo Dil, Ka, Zu, Pem", "Ka, Zu, Mo Dil, Pem", "Zu, Ka, Pem, Mo Dil"))
    found = listed(question)
    assert found is not None
    assert found.lines == ((("Mo Dil", "Ka"), "_ stands before _"), (("Zu",), "if _ is first which holds"))
    assert found.options[0] == ("Mo Dil, Ka, Zu, Pem", ("Mo Dil", "Ka", "Zu", "Pem"))
    first, second = lines(found)
    assert second.things == ("Zu",) and second.frame == "if _ is first which holds"
    proposed = ways(first, (row(), groups(2), groups(3)))
    before = [option for way, option in proposed if way == ((("means", 2, "_ stands before _"), ("row", "before")), ("echo", ("listed", True)))]
    assert before == ["Mo Dil, Ka, Zu, Pem"] and tells(proposed, 3)
    assert all(way[0][1][0] == "row" for way, _ in proposed), "the answers list the same things: groups tell nothing apart"
    assert listed((question[0], question[1], ("Ka stands before Zu", "Zu is last"))) is None
    some = listed((("Ka is there",), "which", ("Ka, Zu", "Zu, Pem", "Ka, Pem")))
    assert some is not None
    there = [option for way, option in ways(lines(some)[0], (row(), groups(2))) if way == ((("means", 1, "_ is there"), ("groups2", ("in", 0))), ("echo", ("listed", True)))]
    assert there == ["Ka, Zu", "Ka, Pem"]


def test_what_a_line_means_is_learned_from_which_order_listed_is_right() -> None:
    rng, reasoner = Random(3), Reasoner(kept={})
    reasoner.learn([dealt(rng) for _ in range(40)])
    asked = [dealt(rng) for _ in range(60)]
    for question, _ in asked:
        reasoner.read(question)
    assert sum(reasoner.says(question) == answer for question, answer in asked) >= 54


def test_whether_the_asking_wants_the_order_that_keeps_the_lines_or_the_one_that_fails_is_learned_under_its_words() -> None:
    rng, reasoner = Random(4), Reasoner(kept={})
    reasoner.learn([dealt(rng, fails=n % 2 == 1) for n in range(80)])
    asked = [dealt(rng, fails=n % 2 == 1) for n in range(60)]
    for question, _ in asked:
        reasoner.read(question)
    assert sum(reasoner.says(question) == answer for question, answer in asked) >= 54


def test_a_frame_with_a_word_more_is_read_by_what_its_words_meant() -> None:
    rng, reasoner = Random(5), Reasoner(kept={})
    taught = [dealt(rng) for _ in range(40)]
    asked = [dealt(rng, more="mo") for _ in range(60)]
    for question, _ in asked:
        reasoner.read(question)
    alone = sum(reasoner.says(question) == answer for question, answer in asked)
    reasoner.learn(taught)
    assert alone <= 30 and sum(reasoner.says(question) == answer for question, answer in asked) >= 54
