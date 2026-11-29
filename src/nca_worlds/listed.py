"""Answers that are arrangements themselves.

Where every answer offered lists things set apart by commas, an answer shows an arrangement: under a layout
that a list can show, each thing's place (in a row, where it stands in the list; in two groups, whether it is
listed at all). A line that shows one or two of the things listed anywhere is a statement of them: under a
meaning for its frame it holds in an answer's arrangement or fails there, and nothing has to be tried.

Each line is read by itself. A way of answering is what a line's frame means, and whether the line holds; it is
offered for every answer of which that is so. The core's learner shares the belief in a meaning among the
answers it gives (§82.22), so a meaning that holds in every answer favours none, and under right meanings the
answer in which every line holds has every line's share while each other answer lacks one. What a frame means
is learned from answers and starts from what its words meant in other frames (``pieces``), so a sentence met
once is read by its words; whether the sentence asking wants the answer in which the lines hold, or the one in
which some line fails, is learned under its words. A meaning and "holds" are offered for the same answers as
the opposite meaning and "fails", and no answer tells the two apart: before any answer a line is taken to
hold in the answer wanted (``pieces.first``).
"""
from __future__ import annotations

import re
from collections.abc import Hashable, Sequence
from typing import NamedTuple

from nca.learning.signs import Way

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


def ways(case: Listed, layouts: Sequence[Layout]) -> list[tuple[Way, Hashable]]:
    """The ways of answering a question whose answers are lists. For each layout a list can show and under
    which the answers offered differ, each line and each meaning its frame may have: a way with the meaning
    and the echo that the line holds, offered for every answer in which it does, and a way with the echo
    that it fails, offered for the others. An answer that leaves a thing of the line unplaced is offered
    neither way."""
    things = sorted({item for _, found in case.options for item in found})
    out: list[tuple[Way, Hashable]] = []
    for layout in layouts:
        if layout.listed is None:
            continue
        shown = [layout.listed(found, things) for _, found in case.options]
        if all(one == shown[0] for one in shown):
            continue
        for found, frame in case.lines:
            held: dict[Hashable, list[bool | None]] = {}
            for at, places in enumerate(shown):
                if places is None or any(thing not in places for thing in found):
                    continue
                for meaning, holds in (layout.two if len(found) == 2 else layout.one(len(places))).items():
                    held.setdefault(meaning, [None] * len(shown))[at] = bool(holds(*(places[thing] for thing in found)))  # type: ignore[arg-type]
            for meaning, each in held.items():
                part = (("means", len(found), frame), (layout.name, meaning))
                out.extend(((part, ("echo", ("listed", value))), option)
                           for (option, _), value in zip(case.options, each, strict=True) if value is not None)
    return out


def tells(proposed: Sequence[tuple[Way, Hashable]], offered: int) -> bool:
    """Whether some way proposed is offered for some of the answers and not for all of them."""
    given: dict[Way, set[Hashable]] = {}
    for way, option in proposed:
        given.setdefault(way, set()).add(option)
    return any(len(options) < offered for options in given.values())
