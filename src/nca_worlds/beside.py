"""Worlds side by side, read by the words of the frames.

Over the frames said together, a word in every frame says nothing. Two other words that never share a frame are
rivals; words joined by rivalry are on one axis, a word with no rival on an axis of its own. A frame then shows
on each axis those of its words that are on it, or none. An axis says nothing or carries a world and a meaning in it for each of its
words, none of them being a word too. Lines bind each axis apart from the others, so what follows is worked out
axis by axis: the product of the worlds, never laid out.

A word may mean one thing in a line and another as an answer (one step north in a line, anywhere north as an
answer). Where lines make no ring they sift nothing, and the answers do. Under a reading of an axis's words in
lines, each word's meaning as an answer is the one that follows in every answered question where the word is
right and in the fewest where it is not. Each axis starts from the reading under which the right answer's word
is oftenest the only word of the axis that follows; then, axis by axis in turn, a reading is taken instead
whenever more answered questions then have the right answer as the only answer that follows. An axis that
can be left saying nothing without loss is left so. An answered question whose lines cannot hold under a
reading counts against the reading like any question it answers wrongly, and forbids nothing: a question
read wrongly holds under no reading, and would leave its frames without one. An axis none of whose words any answered question shows
is read as an axis of the same form already read is, word for word in order: which way round is free.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from functools import lru_cache
from itertools import product

from .frames import words
from .worlds import Meaning, World

Line = tuple[Hashable, str, Hashable]
Answered = tuple[Sequence[Line], tuple[Hashable, Hashable], Sequence[str], str]
NONE = ""
CANNOT = frozenset({"\0"})


def axes(frames: Sequence[str]) -> list[tuple[str, ...]]:
    """The axes of these frames. Words that vary from frame to frame and are joined by rivalry, never sharing a
    frame, go on one axis; what a frame shows on it is those of its words that are on it, in order, and
    ``NONE`` where it has none of them. An axis is the things frames show on it."""
    said = [words(frame) for frame in frames]
    vary = sorted(set().union(*said) - set.intersection(*map(set, said))) if said else []
    group = {word: word for word in vary}

    def root(word: str) -> str:
        while group[word] != word:
            word = group[word]
        return word

    for a in vary:
        for b in vary:
            if a < b and not any(a in one and b in one for one in said):
                group[root(a)] = root(b)
    out = []
    for head in sorted({root(word) for word in vary}):
        shown = {" ".join(word for word in one if word in group and root(word) == head) for one in said}
        out.append(tuple(sorted(shown, key=lambda one: (one == NONE, one))))
    return out


@lru_cache(maxsize=1 << 18)
def on(axis: Sequence[str], sentence: str) -> str:
    """What a frame, or an answer, shows on an axis; ``NONE`` where it shows nothing the axis has."""
    mine = {word for one in axis for word in one.split()}
    shown = " ".join(word for word in words(sentence) if word in mine)
    return shown if shown in axis else NONE


Reading = tuple[Sequence[str], World, Mapping[str, Meaning | None], Mapping[str, Meaning | None]]


class Same(dict[str, str]):
    """Every word for itself: under a reading by axes a frame is its own meaning."""

    def __missing__(self, key: str) -> str:
        return key

    def __contains__(self, key: object) -> bool:
        return True


class Beside:
    """Worlds side by side under one reading: for each axis that says something, its world, what each of its
    words means there in a line, and what it means as an answer. It answers as a world does, a frame being its
    own meaning."""

    def __init__(self, parts: Sequence[Reading]) -> None:
        self.parts = [(axis, world, {word: world.all if one is None else world.meanings[one] for word, one in lined.items()},
                       {word: world.all if one is None else world.meanings[one] for word, one in answered.items()})
                      for axis, world, lined, answered in parts]
        self.meanings = Same()
        self.name = "beside " + "; ".join(f"{world.name} {sorted(lined.items(), key=str)} {sorted(answered.items(), key=str)}"
                                          for _, world, lined, answered in parts)

    def allowed(self, lines: Sequence[tuple[Hashable, str, Hashable]], asked: tuple[Hashable, Hashable]) -> tuple[int, ...] | None:
        out = []
        for axis, world, masks, _ in self.parts:
            one = world.allowed([(a, masks[on(axis, frame)], b) for a, frame, b in lines], asked)
            if one is None:
                return None
            out.append(one)
        return tuple(out)

    def said(self, allowed: tuple[int, ...], frame: str, turned: bool = False, lined: bool = False) -> bool:
        """Whether what the words mean as an answer, or with ``lined`` in a line, holds on every axis."""
        return all(world.said(one, (lines if lined else masks)[on(axis, frame)], turned)
                   for one, (axis, world, lines, masks) in zip(allowed, self.parts, strict=True))

    def denied(self, allowed: tuple[int, ...], frame: str, lined: bool = False) -> bool:
        """Whether what the words mean cannot hold on some axis."""
        return any(world.denied(one, (lines if lined else masks)[on(axis, frame)])
                   for one, (axis, world, lines, masks) in zip(allowed, self.parts, strict=True))

    def follows(self, allowed: tuple[int, ...]) -> tuple[tuple[bool, ...], ...]:
        return tuple(world.follows(one) for one, (_, world, _, _) in zip(allowed, self.parts, strict=True))


def read(axis: Sequence[str], world: World, lined: Mapping[str, Meaning | None], answered: Sequence[Answered],
         seen: dict[tuple[object, ...], int | None]) -> tuple[dict[str, Meaning | None], list[frozenset[str]]] | None:
    """Under these meanings of an axis's words in lines: what each word means as an answer, and, question by
    question, the words that then follow, ``CANNOT`` where the question's lines cannot hold: the reading does
    not answer that question, which counts against it and forbids nothing, so that one question read wrongly
    costs every reading alike; ``None`` where no question's lines can hold. A word's meaning as an answer is
    one that follows in every other question where it is right and in the fewest where it is not. ``seen``
    keeps what lines allowed, to be used again."""
    masks = {word: world.all if one is None else world.meanings[one] for word, one in lined.items()}
    alloweds = []
    for n, (lines, asked, _, _) in enumerate(answered):
        told = tuple((a, masks[on(axis, frame)], b) for a, frame, b in lines)
        key = (world.name, n, tuple(mask for _, mask, _ in told))
        if key not in seen:
            seen[key] = world.allowed(told, asked)
        alloweds.append(seen[key])
    right = [on(axis, answer) for (_, _, _, answer), allowed in zip(answered, alloweds, strict=True) if allowed is not None]
    held = [allowed for allowed in alloweds if allowed is not None]
    if not held:
        return None
    meant: dict[str, Meaning | None] = {}
    for word in axis:
        best, least = None, sum(one != word for one in right) + 1
        for meaning, mask in world.meanings.items():
            hits = [world.said(allowed, mask) for allowed in held]
            if all(hit for hit, one in zip(hits, right, strict=True) if one == word):
                wrong = sum(hit for hit, one in zip(hits, right, strict=True) if one != word)
                if wrong < least:
                    best, least = meaning, wrong
        meant[word] = best
    answer = {word: world.all if one is None else world.meanings[one] for word, one in meant.items()}
    return meant, [CANNOT if allowed is None else frozenset(word for word in axis if world.said(allowed, answer[word])) for allowed in alloweds]


def fitted(frames: Sequence[str], kept: Mapping[str, World], answered: Sequence[Answered], most: int = 30000,
           first: int = 8, wide: int = 40) -> Beside | None:
    """The reading of these frames by their axes that the answered questions fit best, or ``None`` where the
    frames have no axes or no axis can be read. An answer that shows on an axis nothing the axis has is
    taken to be right when nothing on that axis follows. A question whose lines cannot hold under a reading
    is one the reading does not answer; of readings that score alike, the one with fewer such is tried first. A world offering more than ``most`` readings of an axis is not
    tried on it; an axis's readings are sorted on the ``first`` questions, then those near the best on twice
    as many, until at most ``wide`` are left or every question is used."""
    found = axes(frames)
    if not found or not answered:
        return None
    answered = [one for one in answered if one[3] in one[2]]
    shown = [[[on(axis, option) for axis in found] for option in offered] for _, _, offered, _ in answered]
    right = [list(offered).index(answer) for _, _, offered, answer in answered]
    Choice = tuple[World | None, dict[str, Meaning | None], dict[str, Meaning | None], list[frozenset[str]]]
    choices: list[list[Choice]] = []
    seen: dict[tuple[object, ...], int | None] = {}
    picked = []
    for a, axis in enumerate(found):
        def alone(follow: Sequence[frozenset[str]], a: int = a, axis: Sequence[str] = axis) -> int:
            return sum(one == ({mine[answer][a]} if mine[answer][a] in axis else set())
                       for one, mine, answer in zip(follow, shown, right, strict=False))

        live: list[tuple[World, dict[str, Meaning | None]]] = []
        for world in kept.values():
            if (len(world.meanings) + 1) ** len(axis) <= most:
                live.extend((world, dict(zip(axis, given, strict=True)))
                            for given in product([None, *world.meanings], repeat=len(axis)) if any(one is not None for one in given))
        mine: list[Choice] = [(None, {}, {}, [frozenset(axis)] * len(answered))]
        count = first
        while live:
            count = min(count, len(answered))
            got = [read(axis, world, lined, answered[:count], seen) for world, lined in live]
            marks = [0 if one is None else alone(one[1]) for one in got]
            top = max(marks)
            keep = [n for n, mark in enumerate(marks) if mark and mark >= 0.9 * top]
            if count == len(answered) or len(keep) <= wide:
                for n in sorted(keep, key=lambda n: (-marks[n], sum(one is CANNOT for one in got[n][1])))[:wide]:  # type: ignore[index]
                    full = read(axis, live[n][0], live[n][1], answered, seen)
                    if full is not None:
                        mine.append((live[n][0], live[n][1], *full))
                break
            live, count = [live[n] for n in keep], 2 * count
        choices.append(mine)
        scores = [alone(one[3]) if one[0] is not None else 0 for one in mine]
        picked.append(max(range(len(mine)), key=lambda k: (scores[k], -k)))

    def score(picked: Sequence[int]) -> int:
        live = [a for a in range(len(found)) if choices[a][picked[a]][0] is not None]
        total = 0
        for n, answer in enumerate(right):
            holds = [all(one[a] in choices[a][picked[a]][3][n] if one[a] in found[a] else not choices[a][picked[a]][3][n]
                         for a in live) for one in shown[n]]
            total += holds[answer] and sum(holds) == 1
        return total

    best = score(picked)
    improved = True
    while improved:
        improved = False
        for a in range(len(found)):
            for k in range(len(choices[a])):
                trial = [*picked[:a], k, *picked[a + 1:]]
                got = score(trial)
                if got > best:
                    picked, best, improved = trial, got, True
    for a in range(len(found)):
        if score([*picked[:a], 0, *picked[a + 1:]]) >= best:
            picked[a] = 0
    parts = [(found[a], *choices[a][picked[a]][:3]) for a in range(len(found)) if choices[a][picked[a]][0] is not None]
    met = {word for lines, _, offered, _ in answered for said in (*(frame for _, frame, _ in lines), *offered) for word in words(said)}
    for axis in found:
        if not met & {word for one in axis for word in one.split()}:
            like = next((part for part in parts if len(part[0]) == len(axis) and (NONE in part[0]) == (NONE in axis)), None)
            if like is not None:
                parts.append((axis, like[1], *({mine: given[theirs] for mine, theirs in zip(axis, like[0], strict=True)}  # type: ignore[arg-type]
                                                for given in like[2:])))
    return Beside(parts) if parts else None  # type: ignore[arg-type]
