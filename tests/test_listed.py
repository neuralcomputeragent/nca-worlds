"""Answers that list the things, in made-up words: each line is a case of its own, tested against every answer;
what its frame means is learned from answers, and the lines of a question are taken to hold together."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import permutations
from random import Random

from nca_worlds.arranged import chosen, groups, row
from nca_worlds.listed import agreeing, leaning, lines, listed, stated, tells, ways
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
    proposed = ways(first, (row(), groups(2), chosen()))
    before = [option for way, option in proposed if way == ((("means", 2, "_ stands before _"), ("row", "before")), ("echo", ("listed", True)))]
    assert before == ["Mo Dil, Ka, Zu, Pem"] and tells(proposed, 3)
    assert all(way[0][1][0] == "row" for way, _ in proposed), "the answers list the same things: none is chosen over another"
    assert listed((question[0], question[1], ("Ka stands before Zu", "Zu is last"))) is None
    some = listed((("Ka is there",), "which", ("Ka, Zu", "Zu, Pem", "Ka, Pem")))
    assert some is not None
    there = [option for way, option in ways(lines(some)[0], (row(), chosen())) if way == ((("means", 1, "_ is there"), ("chosen", ("in", 0))), ("echo", ("listed", True)))]
    assert there == ["Ka, Zu", "Ka, Pem"]
    pair = listed((("if Ka is there so is Zu",), "which", ("Ka, Zu", "Zu, Pem", "Ka, Pem")))
    assert pair is not None and lines(pair)[0].things == ("Ka", "Zu")
    then = [option for way, option in ways(lines(pair)[0], (chosen(),)) if way == ((("means", 2, "if _ is there so is _"), ("chosen", 0b1101)), ("echo", ("listed", True)))]
    assert then == ["Ka, Zu", "Zu, Pem"], "where the first is chosen so is the second: only the list with Ka and without Zu fails"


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


CHOICES: dict[str, tuple[int, Callable[[set[str], Sequence[str]], bool]]] = {
    "sof": (2, lambda picked, of: of[0] not in picked or of[1] in picked),
    "nub": (2, lambda picked, of: not (of[0] in picked and of[1] in picked)),
    "eld": (2, lambda picked, of: (of[0] in picked) != (of[1] in picked)),
    "gan": (1, lambda picked, of: of[0] in picked),
    "wex": (1, lambda picked, of: of[0] not in picked),
}


def picked(rng: Random) -> tuple[Question, str]:
    """Six things of which some are chosen, and three lines true of the choice: where the first is chosen so
    is the second ("sof"), not both ("nub"), one and not the other ("eld"), chosen ("gan"), left out ("wex").
    Four lists are offered, of which only one keeps every line."""
    names: list[str] = []
    while len(names) < 6:
        name = "".join(rng.choice(SOUNDS) for _ in range(4))
        if name not in names:
            names.append(name)
    every = [{name for at, name in enumerate(names) if bits >> at & 1} for bits in range(1, 63)]
    while True:
        hidden = rng.choice(every)
        said = [(frame, tuple(rng.sample(names, count))) for frame, (count, _) in CHOICES.items() for _ in range(6)]
        true = sorted({one for one in said if CHOICES[one[0]][1](hidden, one[1])})
        if len(true) < 3:
            continue
        told = rng.sample(true, 3)
        lose = [one for one in every if not all(CHOICES[frame][1](one, of) for frame, of in told)]
        if len(lose) >= 3:
            break
    offered = [hidden, *rng.sample(lose, 3)]
    rng.shuffle(offered)
    text = tuple(" ".join((of[0], frame, *of[1:])) for frame, of in told)
    return (text, "wug lom", tuple(", ".join(sorted(one)) for one in offered)), ", ".join(sorted(hidden))


def test_what_a_line_says_of_things_chosen_is_learned_from_which_list_is_right() -> None:
    rng, reasoner = Random(7), Reasoner(kept={})
    reasoner.learn([picked(rng) for _ in range(60)])
    asked = [picked(rng) for _ in range(60)]
    for question, _ in asked:
        reasoner.read(question)
    assert sum(reasoner.says(question) == answer for question, answer in asked) >= 54


def moved(rng: Random) -> tuple[Question, str]:
    """Six things in a hidden order of which no line speaks. Four orders are offered: the hidden one and three
    made from it by changing the places of two things, as an answer that breaks one thing laid down is made
    from the one that keeps all."""
    names: list[str] = []
    while len(names) < 6:
        name = "".join(rng.choice(SOUNDS) for _ in range(4))
        if name not in names:
            names.append(name)
    rng.shuffle(names)
    offered = [list(names)]
    for first, second in rng.sample([(a, b) for a in range(6) for b in range(a + 1, 6)], 3):
        other = list(names)
        other[first], other[second] = other[second], other[first]
        offered.append(other)
    rng.shuffle(offered)
    return ((), "wug lom", tuple(", ".join(order) for order in offered)), ", ".join(names)


def test_how_far_the_other_answers_say_as_an_answer_does_is_marked_and_weighed_by_what_answers_taught() -> None:
    case = listed(((), "which", ("Ka, Zu, Pem, Mo, Li", "Ka, Pem, Zu, Mo, Li", "Zu, Ka, Pem, Mo, Li", "Ka, Zu, Pem, Li, Mo")))
    assert case is not None and case.lines == ()
    found = stated(case, (row(), chosen()))
    assert all(0 < sum(each) < 4 for _, each in found), "only what the answers do not agree on is taken"
    marks = agreeing(found, 4)
    assert marks[0] > max(marks[1:]) and abs(sum(marks)) < 1e-9, "the first is one change from each of the others, they two from each other"
    same = listed(((), "which", ("Ka, Zu", "Ka, Zu")))
    assert same is not None and agreeing(stated(same, (row(), chosen())), 2) == [0.0, 0.0]
    rows = [[mark] for mark in marks]
    assert leaning([]) == [0.0] and leaning([(rows, 0)] * 20)[0] > 1.0 and leaning([(rows, 1)] * 20)[0] < 0.0
    assert abs(leaning([(rows, at) for at in range(4)] * 30)[0]) < 0.2, "answers wanted that are marked no higher than the rest teach no weight"
    both = [[mark, float(at == 2)] for at, mark in enumerate(marks)]
    first, second = leaning([(both, 0)] * 20)
    assert first > 1.0 and second < 0.0, "of two marks, the one the answers wanted go with counts and the one they go against counts against"


def test_what_no_line_says_still_shows_where_the_other_answers_are_made_from_the_one_wanted() -> None:
    rng, reasoner = Random(8), Reasoner(kept={})
    taught = [moved(rng) for _ in range(30)]
    asked = [moved(rng) for _ in range(60)]
    for question, _ in asked:
        reasoner.read(question)
    assert sum(reasoner.says(question) == answer for question, answer in asked) == 0, "untaught, nothing is said"
    reasoner.learn(taught)
    assert sum(reasoner.says(question) == answer for question, answer in asked) >= 54
