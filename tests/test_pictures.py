"""Pages drawn here, read into rows of marks, and answered by what made-up sentences taught: no page or puzzle of any
published set is here."""
from __future__ import annotations

from random import Random

import numpy as np

from nca_worlds.frames import Frames
from nca_worlds.pictures import compared, name, parted, question, rows, seen
from nca_worlds.reasoner import Question, Reasoner

HUES = ((200, 40, 40), (40, 160, 40), (40, 60, 200), (200, 160, 30), (160, 40, 180), (30, 170, 170))
SHAPES = ("disc", "square", "wedge", "cross", "frame")
SOUNDS = ("ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu", "ra", "se", "ti", "vo", "zu")


def paper(high: int = 200, wide: int = 320) -> np.ndarray:
    return np.full((high, wide, 3), 245, dtype=np.uint8)


def draw(page: np.ndarray, shape: str, colour: tuple[int, int, int], top: int, left: int, size: int) -> None:
    ys, xs = np.mgrid[0:size, 0:size]
    mask = {
        "disc": (ys - (size - 1) / 2) ** 2 + (xs - (size - 1) / 2) ** 2 <= (size / 2) ** 2,
        "square": np.ones((size, size), dtype=bool),
        "wedge": xs <= ys,
        "cross": (abs(ys - size // 2) <= size // 6) | (abs(xs - size // 2) <= size // 6),
        "frame": (ys < size // 4) | (ys >= size - size // 4) | (xs < size // 4),
    }[shape]
    page[top:top + size, left:left + size][mask] = colour


def word(page: np.ndarray, top: int, left: int, strokes: int) -> None:
    """A dark mark of several pieces set close, as the letters of a word are."""
    for at in range(strokes):
        page[top:top + 12, left + 5 * at:left + 5 * at + 3] = (30, 30, 30)
        page[top + 4 * (at % 2):top + 4 * (at % 2) + 3, left + 5 * at:left + 5 * at + 4] = (30, 30, 30)


def test_a_mark_is_named_by_its_look_wherever_and_however_large_it_is_drawn() -> None:
    page = paper()
    draw(page, "disc", HUES[0], 20, 30, 16)
    word(page, 22, 120, 3)
    draw(page, "square", HUES[2], 20, 220, 16)
    draw(page, "disc", HUES[0], 80, 30, 26)
    word(page, 87, 120, 3)
    draw(page, "wedge", HUES[1], 80, 220, 26)
    page[10:130, 10] = page[10:130, 300] = page[10, 10:301] = page[130, 10:301] = (120, 120, 120)
    first, second = rows(page)
    assert len(first) == len(second) == 3
    assert first[0] == second[0] and first[1] == second[1]
    assert len({first[0], first[1], first[2], second[2]}) == 4


def test_two_like_marks_of_one_row_stay_two_things() -> None:
    page = paper()
    draw(page, "disc", HUES[3], 40, 40, 20)
    draw(page, "disc", HUES[3], 34, 180, 32)
    (small, large), = rows(page)
    assert small != large


def test_the_things_of_a_page_are_set_against_each_other() -> None:
    page = paper()
    page[60:64, 30:90] = (40, 60, 200)
    page[100:104, 150:270] = (40, 60, 200)
    marks = seen(page)
    short, long = marks[0][0][0], marks[1][0][0]
    assert compared(marks, lambda given: True) == [(long, "wider", short), (long, "fuller", short)]
    lines, asked, offered = question(marks, lambda given: True, "x")  # type: ignore[misc]
    assert lines == (f"{long}x wider {short}x", f"{long}x fuller {short}x")
    assert asked == f"{short}x {long}x" and offered == (f"{short}x", f"{long}x")


def test_two_sentences_side_by_side_on_a_row_are_read_apart() -> None:
    page = paper(120, 480)
    kinds = (("disc", HUES[0]), ("square", HUES[1]), ("wedge", HUES[2]))
    for left, (first, second) in ((20, (0, 1)), (300, (1, 2))):
        draw(page, *kinds[first], 20, left, 16)
        word(page, 22, left + 30, 3)
        draw(page, *kinds[second], 20, left + 60, 16)
    draw(page, *kinds[0], 70, 20, 16)
    word(page, 72, 50, 2)
    draw(page, *kinds[2], 70, 80, 16)
    page[20, 300] = 245
    marks = seen(page)
    assert [len(row) for row in marks] == [6, 3]
    assert [len(part) for part in parted(marks[0])] == [3, 3] and parted(marks[1]) == [marks[1]]
    one, said, two, again, _, three = (given for given, _, _ in marks[0])
    assert again == two, "a thing drawn a pixel differently in the next sentence of the row is the same thing"
    assert seen(page, wide=100.0)[0][3][0] != two, "within one sentence two like marks stay two things"
    found = question(marks, lambda given: given in (one, two, three))
    assert found == ((f"{one} {said} {two}", f"{two} {said} {three}"), f"{one} {marks[1][1][0]} {three}", (one, three))
    whole = question(marks, lambda given: given in (one, two, three), wide=100.0)
    assert whole is not None and whole[2] == (one, two, three), "a row of four things is no sentence: the page is taken for a picture"


def taller(rng: Random) -> tuple[Question, str]:
    """Things in a row told pair by pair one way or the other; asked which of two is more, or less."""
    order = ["".join(rng.choice(SOUNDS) for _ in range(3)) for _ in range(rng.randint(3, 5))]
    lines = [f"{high} tops {low}" if rng.random() < 0.5 else f"{low} trails {high}" for high, low in zip(order, order[1:], strict=False)]
    rng.shuffle(lines)
    i, j = sorted(rng.sample(range(len(order)), 2))
    pair = [order[i], order[j]]
    rng.shuffle(pair)
    up = rng.random() < 0.5
    return (tuple(lines), f"which {'tops' if up else 'trails'} , {pair[0]} or {pair[1]}", tuple(pair)), order[i] if up else order[j]


def ranked(rng: Random) -> tuple[np.ndarray, int]:
    """A page of three creatures: two rows say who beats whom, a third asks of the two never shown together."""
    kinds = rng.sample(SHAPES, 3)
    hues = rng.sample(HUES, 3)
    page = paper()
    for row, (winner, loser) in enumerate(((0, 1), (1, 2))):
        draw(page, kinds[winner], hues[winner], 20 + 40 * row, 40, 16)
        word(page, 22 + 40 * row, 130, 3)
        draw(page, kinds[loser], hues[loser], 20 + 40 * row, 230, 16)
    pair = rng.sample((0, 2), 2)
    draw(page, kinds[pair[0]], hues[pair[0]], 140, 40, 16)
    word(page, 142, 135, 2)
    draw(page, kinds[pair[1]], hues[pair[1]], 140, 230, 16)
    return page, pair.index(0)


def test_what_sentences_taught_answers_pages_never_answered() -> None:
    rng = Random(5)
    pages = [ranked(rng) for _ in range(70)]
    read = [seen(page) for page, _ in pages]
    reader = Frames()
    for marks in read:
        reader.take(" ".join(given for given, _, _ in row) for row in marks)
    asked = [question(marks, reader.thing, name(at)) for at, marks in enumerate(read)]
    assert all(one is not None and len(one[0]) == 2 for one in asked)
    told = [taller(rng) for _ in range(150)]
    scores = []
    for taught in (True, False):
        reasoner = Reasoner(kept={})
        if taught:
            for one, _ in told:
                reasoner.read(one)
        for one in asked:
            reasoner.read(one)  # type: ignore[arg-type]
        if taught:
            reasoner.learn(told[:25])
        scores.append(sum(reasoner.says(one) == one[2][port] for one, (_, port) in zip(asked[30:], pages[30:], strict=True)))  # type: ignore[arg-type, index]
    assert scores[0] >= 34 and scores[0] >= scores[1] + 8, scores
    reasoner.learn([(one, one[2][port]) for one, (_, port) in zip(asked[:10], pages[:10], strict=True)])  # type: ignore[index, misc]
    assert sum(reasoner.says(one) == one[2][port] for one, (_, port) in zip(asked[30:], pages[30:], strict=True)) >= 36  # type: ignore[arg-type, index]
