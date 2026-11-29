"""What the parts of a way of answering are made of, so that what was learned of one part is believed of another
made of the same (core §82.15)."""
from __future__ import annotations

from collections.abc import Hashable
from functools import cache

from nca.learning.signs import Part

from .beside import NONE, axes, on
from .worlds import Meaning


def first(piece: Hashable, said: float = 2 / 3) -> float:
    """What a piece is drawn towards before any credit: that a line holds in the answer wanted, ``said``;
    that it fails there, the rest; anything else, a half. A line is taken to say what is so."""
    if isinstance(piece, tuple) and piece[0] == "holds":
        return said if piece[1] else 1 - said
    return 0.5


def made(part: Part) -> tuple[Hashable, ...]:
    """A reading is made of its world, each frame's meaning and what each lone word does (``turns``); a tie
    of the world, what follows and the answer, or, where several pairs are asked about, of the world,
    whether something follows of every pair and the same of all, and the answer; the echo of an answer
    naming a thing of what it says, whatever the frame; and the meaning of a frame of things arranged,
    of a counting or of a joining, of that meaning for each of its words, so that a frame not yet
    answered about starts from what its words meant in others."""
    if part[0] == "reading":
        name, meant = part[1]  # type: ignore[misc]
        return (("world", name), *turns(meant), *(("means", name, frame, meaning) for frame, meaning in meant))
    if part[0] == "named":
        return (("names", None if part[1] is None else part[1][1]),)  # type: ignore[index]
    if isinstance(part[0], tuple) and part[0][0] == "means":
        return tuple(("word", part[0][1], word, part[1]) for word in str(part[0][2]).split() if word != "_")
    if part[0] == "echo" and isinstance(part[1], tuple) and part[1][0] == "listed":
        return (("holds", part[1][1]),)
    if part[0] != "says":
        return ()
    (name, _), follows, key = part[1]  # type: ignore[misc]
    if follows and follows[0] == "pairs":
        told = all(one is not None and any(one) for one in follows[1])
        follows = ("alike", len(set(follows[1])) == 1 if told else None)
    return (("ties", name, follows, key),)


@cache
def turns(meant: tuple[tuple[str, Meaning], ...]) -> list[Hashable]:
    """For each word that stands alone on an axis of these frames beside an axis of two rivals: whether a
    frame with the word means what the frame with the other rival means without it. The piece names the
    word, so what a word was found to do is there wherever the word is met again."""
    given = dict(meant)
    found = axes(list(given)) if len(given) > 2 else []
    pairs = [axis for axis in found if len(axis) == 2 and NONE not in axis]
    out: list[Hashable] = []
    for lone in (axis for axis in found if len(axis) == 2 and axis[1] == NONE):
        for first, second in pairs:
            at = {(on((first, second), frame), on(lone, frame)): meaning for frame, meaning in given.items()}
            if len(at) == 4 == len(given):
                out.append(("turns", lone[0], at[first, lone[0]] == at[second, NONE] and at[second, lone[0]] == at[first, NONE]))
    return out
