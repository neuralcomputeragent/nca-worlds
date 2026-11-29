"""Answers that are arrangements themselves.

Where every answer offered lists things set apart by commas, an answer shows an arrangement: under a layout
that a list can show, each thing's place (in a row, where it stands in the list; in two groups, whether it is
listed at all). A line that shows one or two of the things listed anywhere is a statement of them: under a
meaning for its frame it holds in an answer's arrangement or fails there, and nothing has to be tried.

The meanings of one line are rivals; the lines of a question hold together. So each line is a case of its own
for the learner, with the question's answer: a way of answering is what the line's frame means, and whether
the line holds, offered for every answer of which that is so. The core's learner shares the belief in a
meaning among the answers it gives (§82.22), so a meaning that holds in every answer favours none. An answer
is then believed by the product of what the lines give it (``believed``). What a frame means is
learned from answers and starts from what its words meant in other frames (``pieces``), so a sentence met once
is read by its words; whether the sentence asking wants the answer in which the lines hold, or the one in
which some line fails, is learned under its words. A meaning and "holds" are offered for the same answers as
the opposite meaning and "fails", and no answer tells the two apart: before any answer a line is taken to
hold in the answer wanted (``pieces.first``).
"""
from __future__ import annotations

import re
from collections.abc import Hashable, Sequence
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
    """A question as lines about the things its answers list, or ``None`` where some answer is no list of two
    things or more, each named in at most ``long`` words, or no line shows one or two of them. A thing is
    found in a line where its name stands as it is written in the answers; the sentence asking is a line
    too where it shows a thing."""
    options = tuple((option, tuple(" ".join(_names(item)) for item in option.split(","))) for option in question[2])
    if len(options) < 2 or any(len(found) < 2 or any(not 1 <= len(item.split()) <= long for item in found) for _, found in options):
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
    offered for the others. An answer that leaves a thing of the line unplaced is offered neither way."""
    things = sorted({item for _, found in line.options for item in found})
    out: list[tuple[Way, Hashable]] = []
    for layout in layouts:
        if layout.listed is None:
            continue
        shown = [layout.listed(found, things) for _, found in line.options]
        if all(one == shown[0] for one in shown):
            continue
        held: dict[Hashable, list[bool | None]] = {}
        for at, places in enumerate(shown):
            if places is None or any(thing not in places for thing in line.things):
                continue
            for meaning, holds in (layout.two if len(line.things) == 2 else layout.one(len(places))).items():
                held.setdefault(meaning, [None] * len(shown))[at] = bool(holds(*(places[thing] for thing in line.things)))  # type: ignore[arg-type]
        for meaning, each in held.items():
            part = (("means", len(line.things), line.frame), (layout.name, meaning))
            out.extend(((part, ("echo", ("listed", value))), option)
                       for (option, _), value in zip(line.options, each, strict=True) if value is not None)
    return out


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
