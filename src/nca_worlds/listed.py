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
"""
from __future__ import annotations

import re
from collections.abc import Hashable, Iterable, Sequence
from math import log
from typing import NamedTuple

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
    things each named in at most ``long`` words, or none lists two, or no line shows one or two of them. A
    thing is found in a line where its name stands as it is written in the answers; the sentence asking is
    a line too where it shows a thing."""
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
    return Listed(tuple(dict.fromkeys(lines)), " ".join(words(question[1])), options) if lines else None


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


def believed(case: Listed, learner: Signed[Line], together: bool = True) -> Hashable | None:
    """The answer most believed where the answers are lists, or ``None`` where no line tells some answers
    from others. Each line that tells gives the answers its beliefs under the learner, made to sum to one;
    an answer it says nothing of has an even share. The lines hold together, so an answer's belief is the
    product of what the lines give it; without ``together``, the sum."""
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
            share = mine[option] / whole if whole > 0 and mine[option] > 0 else 1 / len(offered)
            behind[option] += log(share) if together else share
    return max(offered, key=lambda option: (behind[option], option)) if told else None


def tells(proposed: Sequence[tuple[Way, Hashable]], offered: int) -> bool:
    """Whether some way proposed is offered for some of the answers and not for all of them."""
    given: dict[Way, set[Hashable]] = {}
    for way, option in proposed:
        given.setdefault(way, set()).add(option)
    return any(len(options) < offered for options in given.values())
