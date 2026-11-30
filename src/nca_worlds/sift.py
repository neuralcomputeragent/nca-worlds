"""Which readings the sentences themselves point to, before any answer.

Lines written of one arrangement hold together. A reading (a world and a meaning for each frame) under which the
lines of some question cannot all hold is wrong whatever the answers are. Of the readings never so contradicted,
one that says little is contradicted by nothing, so that it was not is no evidence for it: the agent writes
questions of its own, the things of a question and the frames of its lines between pairs drawn at random, and a
reading under which a share ``c`` of these still hold is made ``1/c`` times likelier by each real question that
holds. The readings left are those whose share is within two standard errors of the least and that no other
reading is tighter than outright: one under which every scramble that holds also holds under them, and fewer do.

Whether lines can hold is found by narrowing pair by pair, which misses some sets of lines that cannot; and lines
that make no ring contradict under hardly any reading, so that the readings that say most would be left, right
or not. The sifting therefore says nothing unless enough of the pieces read make a ring. For the same reason
answers, once there are some, overrule a sifting they contradict (``overruled``).
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from math import log, sqrt
from random import Random

from .worlds import Meaning, World

Lines = Sequence[tuple[Hashable, str, Hashable]]
Reading = tuple[str, dict[str, Meaning]]


def apart(lines: Lines) -> list[list[tuple[Hashable, str, Hashable]]]:
    """The lines of a question, parted into groups that share no thing."""
    group: dict[Hashable, Hashable] = {}

    def root(thing: Hashable) -> Hashable:
        while group.setdefault(thing, thing) != thing:
            thing = group[thing]
        return thing

    for a, _, b in lines:
        group[root(a)] = root(b)
    out: dict[Hashable, list[tuple[Hashable, str, Hashable]]] = {}
    for line in lines:
        out.setdefault(root(line[0]), []).append(line)
    return list(out.values())


def holds(world: World, meant: Mapping[str, Meaning], lines: Lines) -> bool:
    """Whether the lines whose frames are given a meaning can all hold."""
    told = [(a, world.meanings[meant[frame]], b) for a, frame, b in lines if frame in meant]
    return not told or world.allowed(told, (told[0][0], object())) is not None


def uncontradicted(world: World, frames: Sequence[str], pieces: Sequence[Lines]) -> list[dict[str, Meaning]]:
    """Every meaning for each frame under which each piece holds, frames given meanings one at a time and a
    start that already contradicts some piece not carried further."""
    out: list[dict[str, Meaning]] = []
    showing = [[lines for lines in pieces if any(frame == one for _, one, _ in lines)] for frame in frames]

    def grow(meant: dict[str, Meaning]) -> None:
        if len(meant) == len(frames):
            out.append(dict(meant))
            return
        frame = frames[len(meant)]
        for meaning in world.meanings:
            meant[frame] = meaning
            if all(holds(world, meant, lines) for lines in showing[len(meant) - 1]):
                grow(meant)
            del meant[frame]

    grow({})
    return out


def scrambled(pieces: Sequence[Lines], rng: Random, count: int) -> list[Lines]:
    """Questions of the agent's own: the things of a piece, twice its lines, between pairs drawn at random and
    each in a frame drawn from the piece's own lines."""
    out: list[Lines] = []
    for _ in range(count):
        lines = rng.choice(pieces)
        things = sorted({thing for a, _, b in lines for thing in (a, b)}, key=str)
        pairs = [rng.sample(things, 2) for _ in range(2 * len(lines))]
        out.append([(a, rng.choice(lines)[1], b) for a, b in pairs])
    return out


def ringed(lines: Lines) -> bool:
    """Whether some of the lines make a ring: as many pairs written of as things, or more."""
    return len({frozenset((a, b)) for a, _, b in lines if a != b}) >= len({thing for a, _, b in lines for thing in (a, b)})


def standing(kept: Mapping[str, World], pieces: Sequence[Lines]) -> list[Reading]:
    """Every reading, in every world, that the pieces making a ring never contradict."""
    pieces = [lines for lines in pieces if len(lines) > 1]
    frames = sorted({frame for lines in pieces for _, frame, _ in lines},
                    key=lambda frame: -sum(frame == one for lines in pieces for _, one, _ in lines))
    rings = [lines for lines in pieces if ringed(lines)]
    return [(name, meant) for name, world in kept.items() for meant in uncontradicted(world, frames, rings)]


def overruled(left: list[Reading], standing: Callable[[], Sequence[Reading]], score: Callable[[Reading], float],
              odds: float, most: int) -> list[Reading]:
    """The readings to offer once questions are answered, ``score`` being the log of the chance a reading
    gives the answers. That a reading forbids much the lines never did is evidence only as far as the test of
    what cannot hold is sound; what was answered needs no such test. Where a reading the lines never
    contradicted makes the answers ``odds`` times likelier than the best of those the sifting left, the
    sifting is overruled: the never-contradicted readings within ``odds`` of the best by the answers are
    offered. The sifting stands where its best reading already gives the answers within ``odds`` of
    certainty, or where more than ``most`` readings were never contradicted."""
    best = max(map(score, left))
    if best >= -log(odds):
        return left
    wider = standing()
    if len(wider) > most:
        return left
    scores = [score(reading) for reading in wider]
    top = max(scores, default=best)
    if top < best + log(odds):
        return left
    return [reading for reading, one in zip(wider, scores, strict=True) if one >= top - log(odds)]


def left(kept: Mapping[str, World], pieces: Sequence[Lines], rng: Random, most: int = 20000,  # noqa: PLR0913
         first: int = 60, then: int = 400, few: int = 5, fit: Callable[[Reading], bool] | None = None) -> list[Reading] | None:
    """The readings never contradicted by the pieces that say most, or ``None`` where fewer than ``few`` of
    the pieces make a ring, there are too many readings to try, or none is left. ``first`` scrambles sort all
    of them, ``then`` more the best of those."""
    pieces = [lines for lines in pieces if len(lines) > 1]
    if sum(map(ringed, pieces)) < few:
        return None
    frames = {frame for lines in pieces for _, frame, _ in lines}
    if not pieces or sum(len(world.meanings) ** len(frames) for world in kept.values()) > most:
        return None
    readings = standing(kept, pieces)
    if fit is not None:
        readings = [reading for reading in readings if fit(reading)] or readings
    for count in (first, then):
        if len(readings) < 2:
            break
        mixed = scrambled(pieces, rng, count)
        held = [sum(1 << n for n, lines in enumerate(mixed) if holds(kept[name], meant, lines)) for name, meant in readings]
        share = [one.bit_count() / count for one in held]
        least = min(share)
        edge = least + 2 * sqrt(max(least * (1 - least), 1 / count) / count)
        tighter = set(held)
        readings = [reading for reading, one, mine in zip(readings, share, held, strict=True)
                    if one <= edge and not any(other != mine and other & ~mine == 0 for other in tighter)]
    return readings or None
