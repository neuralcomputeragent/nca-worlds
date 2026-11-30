"""Answers that are arrangements themselves.

Where the answers offered list things set apart by commas, an answer shows an arrangement: under a layout
that a list can show, each thing's place (in a row, where it stands in the list; as a choice, whether it is
listed at all). A line that shows one or two of the things listed anywhere is a statement of them: under a
meaning for its frame it holds in an answer's arrangement or fails there, and nothing has to be tried.

The meanings of one line are rivals; the lines of a question hold together. So each line is a case of its own
for the learner, with the question's answer: a way of answering is what the line's frame means, and whether
the line holds, offered for every answer of which that is so. The core's learner shares the belief in a
meaning among the answers it gives (§82.22), so a meaning that holds in every answer favours none. An answer
is then believed by the product of what the lines give it (``believed``). A word is first taken to mean
one thing in all its sentences (``went``), and a line is offered the meanings some word of its frame kept;
among them what a frame means is learned from answers and starts from what its words meant in other frames
(``pieces``), so a sentence met once is read by its words; whether the sentence asking wants the answer in which the lines hold, or the one in
which some line fails, is learned under its words. A meaning and "holds" are offered for the same answers as
the opposite meaning and "fails", and no answer tells the two apart: before any answer a line is taken to
hold in the answer wanted (``pieces.first``).

Most of what a question lays down is in no line that can be read so. It still shows in the answers: where
the answer wanted keeps what is laid down and each other answer breaks some of it, the answer wanted says of
most things what most of the answers say. ``stated`` takes every statement of the things listed that the
answers do not agree on, whoever wrote no line of it, and ``agreeing`` marks each answer by how far the others
say as it does.

How much the lines count, and how much that mark, is learned from answers (``weighing``): the lines of each
half of the questions answered are read by a learner taught the other half, so that they are judged by answers
they were not fitted to, and the two weights are those under which the answers wanted are likeliest
(``leaning``). Lines that foretell nothing so are left out; ``believed`` takes both by their weights.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from itertools import permutations
from math import log
from random import Random
from typing import NamedTuple

import numpy as np
from nca.learning.signs import Signed, Way

from .arranged import Layout
from .frames import words

Question = tuple[Sequence[str], str, Sequence[str]]


class Listed(NamedTuple):
    """A question whose answers are lists: its lines that show one or two of the things listed, each as its
    things and its frame; the words of the sentence asking; and each answer offered with the things it
    lists, in order."""

    lines: tuple[tuple[tuple[str, ...], str], ...]
    asked: str
    options: tuple[tuple[str, tuple[str, ...]], ...]


def _names(sentence: str) -> list[str]:
    return re.findall(r"[A-Za-z]+", sentence)


def listed(question: Question, long: int = 3) -> Listed | None:
    """A question as lines about the things its answers list, or ``None`` where some answer is no list of
    things each named in at most ``long`` words, or none lists two. A
    thing is found in a line where its name stands as it is written in the answers; the sentence asking is
    a line too where it shows a thing. A question none of whose lines shows one or two of the things is
    listed with no line: its answers still show arrangements."""
    options = tuple((option, tuple(" ".join(_names(item)) for item in option.split(","))) for option in question[2])
    if (len(options) < 2 or all(len(found) < 2 for _, found in options)
            or any(not 1 <= len(item.split()) <= long for _, found in options for item in found)):
        return None
    names = {tuple(item.split()) for _, found in options for item in found}
    longest = max(len(name) for name in names)
    lines = []
    for sentence in (*question[0], question[1]):
        said, shown, frame, at = _names(sentence), [], [], 0
        while at < len(said):
            size = next((size for size in range(min(longest, len(said) - at), 0, -1) if tuple(said[at:at + size]) in names), 0)
            shown.extend([" ".join(said[at:at + size])] if size else [])
            frame.append("_" if size else said[at].lower())
            at += max(size, 1)
        if 1 <= len(shown) <= 2 and len(set(shown)) == len(shown) and len(frame) > len(shown):
            lines.append((tuple(shown), " ".join(frame)))
    return Listed(tuple(dict.fromkeys(lines)), " ".join(words(question[1])), options)


class Line(NamedTuple):
    """One line of a question whose answers are lists: its things, its frame, the words of the sentence
    asking, and the answers offered with what they list."""

    things: tuple[str, ...]
    frame: str
    asked: str
    options: tuple[tuple[str, tuple[str, ...]], ...]


def lines(case: Listed) -> list[Line]:
    """The lines of a question, each as a case of its own."""
    return [Line(found, frame, case.asked, case.options) for found, frame in case.lines]


def ways(line: Line, layouts: Sequence[Layout]) -> list[tuple[Way, Hashable]]:
    """The ways of answering by one line. For each layout a list can show and under which the answers
    offered differ, and each meaning the line's frame may have: a way with the meaning and the echo that
    the line holds, offered for every answer in which it does, and a way with the echo that it fails,
    offered for the others. A meaning that cannot be judged in some answer, because the answer leaves a
    thing of the line unplaced, is not offered: it would give its belief to the other answers for no
    more reason than that they place the thing."""
    things = sorted({item for _, found in line.options for item in found})
    out: list[tuple[Way, Hashable]] = []
    for layout in layouts:
        if layout.listed is None:
            continue
        shown = [layout.listed(found, things) for _, found in line.options]
        if all(one == shown[0] for one in shown) or any(places is None or any(thing not in places for thing in line.things) for places in shown):
            continue
        held: dict[Hashable, list[bool]] = {}
        for places in shown:
            assert places is not None
            for meaning, holds in (layout.two if len(line.things) == 2 else layout.one(len(places))).items():
                held.setdefault(meaning, []).append(bool(holds(*(places[thing] for thing in line.things))))  # type: ignore[arg-type]
        for meaning, each in held.items():
            if len(each) == len(shown):
                part = (("means", len(line.things), line.frame), (layout.name, meaning))
                out.extend(((part, ("echo", ("listed", value))), option) for (option, _), value in zip(line.options, each, strict=True))
    return out


def went(taught: Iterable[tuple[Line, Hashable]], layouts: Sequence[Layout], odds: float = 20.0, rounds: int = 3) -> dict[tuple[int, str], frozenset[Hashable]]:
    """What each word of the lines answered went with, in lines of so many things: the meanings under which
    the right answers of all the lines with the word are not ``odds`` times less likely than under the best.
    Under a meaning a line's right answer has the chance ``(1 - e) / h`` where the line holds in it and in
    ``h`` answers, ``e / f`` where it fails in it and in ``f``, and an even chance where the meaning cannot
    be judged in that line; ``e``, how often a line fails in the answer wanted, is a third at first and then
    counted from the words' best meanings, ``rounds`` times. A word is thus taken to mean one thing in all
    its sentences, which sharing credit case by case does not ask."""
    seen: dict[tuple[int, str], list[tuple[int, dict[Hashable, tuple[bool, int]]]]] = {}
    for line, answer in taught:
        sides: dict[Hashable, dict[bool, set[Hashable]]] = {}
        for way, option in ways(line, layouts):
            sides.setdefault(way[0][1], {True: set(), False: set()})[way[1][1][1]].add(option)  # type: ignore[index]
        judged = {kind: (answer in side[True], len(side[answer in side[True]])) for kind, side in sides.items()
                  if answer in side[True] or answer in side[False]}
        for word in set(line.frame.split()) - {"_"}:
            seen.setdefault((len(line.things), word), []).append((len(line.options), judged))
    fails, scores, best = 1 / 3, {}, {}
    for _ in range(rounds):
        for key, met in seen.items():
            kinds = {kind for _, judged in met for kind in judged}
            scores[key] = {kind: sum(log((1 - fails if judged[kind][0] else fails) / judged[kind][1]) if kind in judged else -log(offered)
                                     for offered, judged in met) for kind in kinds}
        best = {key: max(found, key=lambda kind: (found[kind], repr(kind))) for key, found in scores.items() if found}
        held = [judged[kind][0] for key, kind in best.items() for _, judged in seen[key] if kind in judged]
        fails = (len(held) - sum(held) + 1) / (len(held) + 2)
    return {key: frozenset(kind for kind, score in found.items() if score >= found[best[key]] - log(odds)) for key, found in scores.items() if found}


def kept(line: Line, proposed: Sequence[tuple[Way, Hashable]], went: dict[tuple[int, str], frozenset[Hashable]]) -> list[tuple[Way, Hashable]]:
    """Of the ways proposed for a line, those whose meaning some word of its frame went with; all of them
    where none of its words was met in a line answered."""
    found = [went[len(line.things), word] for word in set(line.frame.split()) if (len(line.things), word) in went]
    if not found:
        return list(proposed)
    allowed = frozenset().union(*found)
    return [(way, option) for way, option in proposed if way[0][1] in allowed]


def given(case: Listed, learner: Signed[Line]) -> list[float] | None:
    """What the lines of a question give each answer offered, or ``None`` where no line tells some answers
    from others. Each line that tells gives the answers its beliefs under the learner, made to sum to one;
    an answer it says nothing of has an even share. The lines hold together, so an answer is given the
    product of what the lines give it, here as the sum of the logarithms."""
    offered = [option for option, _ in case.options]
    behind = dict.fromkeys(offered, 0.0)
    told = False
    for line in lines(case):
        proposed = list(learner.propose(line))
        if not tells(proposed, len(offered)):
            continue
        told = True
        table = learner.beliefs({part for way, _ in proposed for part in way}, learner.signs(line))
        experts, places = learner.gathered(proposed)
        mine = dict.fromkeys(offered, 0.0)
        for (_, option), belief in zip(proposed, learner.weighed(experts, places, table), strict=True):
            mine[option] += belief  # type: ignore[index]
        whole = sum(mine.values())
        for option in offered:
            behind[option] += log(mine[option] / whole if whole > 0 and mine[option] > 0 else 1 / len(offered))
    return [behind[option] for option in offered] if told else None


def believed(case: Listed, learner: Signed[Line], weights: tuple[float, float] = (1.0, 0.0),
             marks: Sequence[float] | None = None) -> Hashable | None:
    """The answer most believed where the answers are lists, or ``None`` where nothing tells some answers
    from others: by what the lines give each answer (``given``) and by a mark of each (``agreeing``), each
    counted by its weight (``weighing``)."""
    offered = [option for option, _ in case.options]
    by_lines, by_mark = weights
    told = given(case, learner) if by_lines else None
    scores = [by_lines * (told[at] if told is not None else 0.0) + by_mark * (marks[at] if marks else 0.0) for at in range(len(offered))]
    if max(scores) - min(scores) < 1e-12:
        return None
    return max(zip(scores, offered, strict=True))[1]


def tells(proposed: Sequence[tuple[Way, Hashable]], offered: int) -> bool:
    """Whether some way proposed is offered for some of the answers and not for all of them."""
    given: dict[Way, set[Hashable]] = {}
    for way, option in proposed:
        given.setdefault(way, set()).add(option)
    return any(len(options) < offered for options in given.values())


def stated(case: Listed, layouts: Sequence[Layout]) -> Counter[tuple[Hashable, tuple[bool, ...]]]:
    """Every statement of one or two of the things listed that the answers do not agree on, under each layout
    a list can show, counted by its kind (the layout and the meaning) and the answers in which it holds. A
    thing some answer leaves unplaced is left out."""
    things = sorted({item for _, found in case.options for item in found})
    out: Counter[tuple[Hashable, tuple[bool, ...]]] = Counter()
    for layout in layouts:
        if layout.listed is None:
            continue
        shown = [layout.listed(found, things) for _, found in case.options]
        if any(places is None for places in shown) or all(one == shown[0] for one in shown):
            continue
        placed = [thing for thing in things if all(thing in places for places in shown)]  # type: ignore[operator]
        for count in (1, 2):
            meant = [layout.two if count == 2 else layout.one(len(places)) for places in shown]  # type: ignore[arg-type]
            for meaning in set(meant[0]).intersection(*meant[1:]):
                for of in permutations(placed, count):
                    each = tuple(bool(mine[meaning](*(places[thing] for thing in of)))  # type: ignore[index]
                                 for mine, places in zip(meant, shown, strict=True))
                    if 0 < sum(each) < len(each):
                        out[(layout.name, meaning), each] += 1
    return out


def agreeing(found: Counter[tuple[Hashable, tuple[bool, ...]]], answers: int) -> list[float]:
    """For each answer offered, how far the others say as it does: over the statements the answers do not agree
    on (``stated``), the share of the other answers that hold a statement where it does and fail it where it
    does; then how far each answer's sum lies from their mean, in their own spread. All nought where the
    answers do not differ so."""
    sums = [0.0] * answers
    for (_, each), count in found.items():
        kept = sum(each)
        for at, value in enumerate(each):
            sums[at] += count * ((kept if value else answers - kept) - 1) / max(answers - 1, 1)
    mean = sum(sums) / max(answers, 1)
    wide = (sum((one - mean) ** 2 for one in sums) / max(answers, 1)) ** 0.5
    return [0.0] * answers if wide < 1e-12 else [(one - mean) / wide for one in sums]


def leaning(taught: Iterable[tuple[Sequence[Sequence[float]], int]], back: float = 1.0, rounds: int = 30) -> list[float]:
    """How much each mark of the answers counts, from questions each given as the marks of every answer offered
    and the place of the answer wanted: the weights under which the answers wanted are likeliest, an answer's
    chance among those offered going as the sum of its marks by their weights, held back toward nought by
    ``back``. A mark by which the answers wanted stand no higher than the others is left near nought; one by
    which they stand lower, under it. Without questions, nought for one mark."""
    shown = [(np.asarray(marks, dtype=float), wanted) for marks, wanted in taught]
    if not shown:
        return [0.0]
    weights = np.zeros(shown[0][0].shape[1])
    for _ in range(rounds):
        slope, bend = -back * weights, back * np.eye(len(weights))
        for marks, wanted in shown:
            scores = marks @ weights
            chance = np.exp(scores - scores.max())
            chance /= chance.sum()
            mean = chance @ marks
            slope += marks[wanted] - mean
            bend += (marks - mean).T @ (chance[:, None] * (marks - mean))
        step = np.linalg.solve(bend, slope)
        weights += step
        if float(np.abs(step).max()) < 1e-9:
            break
    return [float(one) for one in weights]


def weighing(shown: Sequence[tuple[Listed, Hashable]], layouts: Sequence[Layout],
             taught: Callable[[Sequence[tuple[Line, Hashable]]], Signed[Line]], back: float = 1.0) -> tuple[float, float]:
    """How much the lines count and how much the agreement among the answers, from list questions answered.
    The questions are halved by a fixed shuffle; ``taught`` gives a learner taught the lines of one half, and
    the lines of the other half are read by it, so that what the lines give is judged by answers they were
    not fitted to. The two weights are then fitted together (``leaning``); the lines' is never under nought:
    lines found to foretell nothing are left out, not turned round. With fewer than four questions that
    have lines, the lines count in full and only the mark is weighed."""
    wanted = [[option for option, _ in case.options].index(answer) for case, answer in shown]
    marks = [agreeing(stated(case, layouts), len(case.options)) for case, _ in shown]
    if sum(bool(case.lines) for case, _ in shown) < 4:
        return 1.0, leaning(([[mark] for mark in mine], at) for mine, at in zip(marks, wanted, strict=True))[0]
    told: list[list[float] | None] = [None] * len(shown)
    side = [n % 2 for n in range(len(shown))]
    Random(0).shuffle(side)
    for half in (0, 1):
        learner = taught([(one, answer) for at, (case, answer) in enumerate(shown) if side[at] != half for one in lines(case)])
        for at, (case, _) in enumerate(shown):
            if side[at] == half:
                told[at] = given(case, learner)
    rows = [([[0.0 if mine is None else mine[n], mark] for n, mark in enumerate(of)], at)
            for mine, of, at in zip(told, marks, wanted, strict=True)]
    by_lines, by_mark = leaning(rows, back)
    if by_lines < 0:
        return 0.0, leaning(([[mark] for mark in of], at) for of, at in zip(marks, wanted, strict=True))[0]
    return by_lines, by_mark
