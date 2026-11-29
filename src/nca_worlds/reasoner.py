"""What follows from a question's lines, with nothing told of what its sentences mean.

A question is its lines, the sentence asking, and the answers offered. The reader (``frames``) splits each sentence
into things and a frame. A reading is a world and, for each frame of the question's lines, a meaning in that
world; under a reading the world says what follows of the two things asked about, and a table of the reading's
own says which answer goes with that.

Before any answer, the questions read sift the readings (``sift``) of the worlds written in ``worlds`` and of
every world ``found`` gives. The readings offered are those the sifting left; where it says nothing, because
the lines read make too few rings to contradict anything or there are too many readings to try, they are all
the readings in the worlds written out. Which holds, and its table, are learned from answers by the core's
``nca.learning.signs.Signed``: the signs of a question are its words, a reading is kept whole and starts from
pieces (its world, each frame's meaning), and its table is counted under it. A tie of the table is also made of
whether it agrees with the echo: that an answer worded like a frame read is right when that frame's meaning
follows of the two things asked about, and an answer worded like no frame when none of those do; where the
reading gives that frame no meaning the echo says nothing. How far the echo is to
be trusted is learned like any piece, so a tie learned on one kind of question is there for the next.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from itertools import product
from random import Random

from nca.learning.signs import Part, Signed, Way

from .found import found
from .frames import Frames, words
from .sift import Reading, apart, left
from .worlds import Meaning, World, worlds

Question = tuple[tuple[str, ...], str, tuple[str, ...]]
Case = tuple[tuple[tuple[str, str, str], ...], tuple[str, str], tuple[tuple[str, str], ...]]


class Reasoner:
    """Reads questions, learns from answers what their frames mean, and answers new ones.

    ``hold`` is how many cases a start counts for in the learner; ``most`` is how many readings of one question a
    world may offer, where the questions read did not sift them, before it is left out of that question; ``kept``
    are the worlds written out, the three of ``worlds()`` unless given; ``tried`` are the worlds the sifting
    tries besides, every one ``found`` gives unless given; ``sample`` is how many pieces of the questions read
    one sifting looks at, at most.
    """

    def __init__(self, hold: float = 5.0, most: int = 3000, kept: dict[str, World] | None = None,
                 tried: dict[str, World] | None = None, sample: int = 400, seed: int = 0) -> None:
        self.frames, self.most, self.sample, self.seed = Frames(), most, sample, seed
        self.worlds = worlds() if kept is None else kept
        self.every = {**(found(known=tuple(self.worlds.values())) if tried is None else tried), **self.worlds}
        self.read_: list[Question] = []
        self._signs: dict[Case, frozenset[str]] = {}
        self._proposed: dict[Case, list[tuple[Way, Hashable]]] = {}
        self._left: dict[str, list[Reading] | None] | None = None
        self._frames: list[str] = []
        self.learner: Signed[Case] = Signed(self.propose, lambda case: self._signs[case], made=self.made, hold=hold,
                                            under=lambda part: part[1][:2] if part[0] == "says" else None)  # type: ignore[index]

    def read(self, question: Question) -> None:
        """Take a question's sentences as text, the answers offered among them; which answer is right is
        neither needed nor used."""
        self.frames.take([*question[0], question[1], *question[2]])
        self.read_.append(question)
        self._left = None
        self._proposed.clear()

    def case(self, question: Question) -> Case:
        """A question as lines of thing, frame, thing; the two things asked about; and each answer with the frame
        it is written in. A line that does not show two things is left out."""
        lines = []
        for line in question[0]:
            things, frame = self.frames.split(line)
            if len(things) == 2:
                lines.append((things[0], frame, things[1]))
        asked = self.frames.split(question[1])[0]
        pair = (asked[0], asked[-1]) if asked else ("", "")
        options = []
        for option in question[2]:
            things, frame = self.frames.split(option)
            options.append((option, frame if things in ((), pair) else frame + " turned"))
        case = (tuple(lines), pair, tuple(options))
        self._signs[case] = frozenset(words(" ".join((*question[0], question[1]))))
        return case

    def left(self) -> dict[str, list[Reading] | None]:
        """For each frame, the readings the questions read leave for the frames it is said with, or ``None``
        where they were not sifted. Frames go together when they are said of things some lines join."""
        if self._left is None:
            cases = [self.case(question) for question in self.read_]
            pieces = [piece for case in cases for piece in apart(case[0])]
            group: dict[str, str] = {}

            def root(frame: str) -> str:
                while group.setdefault(frame, frame) != frame:
                    frame = group[frame]
                return frame

            for piece in pieces:
                for _, frame, _ in piece:
                    group[root(frame)] = root(piece[0][1])
            self._left, self._frames = {}, sorted(group)
            for head in sorted({root(frame) for frame in group}):
                mine = [piece for piece in pieces if root(piece[0][1]) == head]
                rng = Random(self.seed)
                mine = sorted(rng.sample(mine, min(self.sample, len(mine))), key=len, reverse=True)
                asked = [case for case in cases if case[0] and root(case[0][0][1]) == head]
                kept = left(self.every, mine, rng, fit=lambda reading, asked=asked: self.telling(reading, asked))
                for frame in group:
                    if root(frame) == head:
                        self._left[frame] = kept
        return self._left

    def telling(self, reading: Reading, cases: Sequence[Case], most: int = 60) -> bool:
        """Whether the questions read have, under a reading, at least as many outcomes as answers are offered.
        A reading under which every question comes out alike could not tell the answers offered apart,
        whatever goes with what. At most ``most`` questions are looked at."""
        if not cases:
            return True
        name, meant = reading
        world, seen, needed = self.every[name], set(), min(len(case[2]) for case in cases)
        for lines, asked, _ in cases[:most]:
            if all(frame in meant for _, frame, _ in lines):
                allowed = world.allowed([(a, world.meanings[meant[frame]], b) for a, frame, b in lines], asked)
                seen.add(None if allowed is None else world.follows(allowed))
                if len(seen) >= needed:
                    return True
        return False

    def readings(self, kinds: Sequence[str]) -> list[tuple[str, dict[str, Meaning]]]:
        """The readings offered for these frames: those the questions read left, each a meaning for every frame
        said with these, or, where they left none, every meaning for each of these frames in each world written
        out that does not offer too many."""
        if not kinds:
            return []
        sifted = self.left().get(kinds[0])
        if sifted is not None and all(frame in sifted[0][1] for frame in kinds):
            return list(sifted)
        return [(name, dict(zip(kinds, given, strict=True))) for name, world in self.worlds.items()
                if len(world.meanings) ** len(kinds) <= self.most for given in product(world.meanings, repeat=len(kinds))]

    def propose(self, case: Case) -> list[tuple[Way, Hashable]]:
        """Every reading offered for the case with, for each answer offered, the way that gives it: the reading
        and the tie of what follows under it to that answer. A reading under which the lines cannot hold gives
        no answer."""
        if case not in self._proposed:
            lines, asked, options = case
            kinds = sorted({frame for _, frame, _ in lines})
            offered = self.readings(kinds)
            like: dict[str, tuple[str, bool] | None] = {}
            for _, key in options:
                bare = key.removesuffix(" turned")
                near = sorted((frame for frame in self._frames if set(words(bare)) <= set(words(frame))),
                              key=lambda frame: (len(words(frame)), frame))
                like[key] = (near[0], key != bare) if near else None
            out: list[tuple[Way, Hashable]] = []
            for name, meant in offered:
                world = self.every[name]
                reading = (name, tuple(sorted(meant.items())))
                allowed = world.allowed([(a, world.meanings[meant[frame]], b) for a, frame, b in lines], asked)
                if allowed is None:
                    out.append(((("reading", reading), ("says", (reading, "cannot hold", "", None))), None))
                    continue
                follows = world.follows(allowed)
                echoed: dict[str, bool | None] = {}
                for key, hit in like.items():
                    if hit is not None and hit[0] in meant:
                        mask = world.meanings[meant[hit[0]]]
                        echoed[key] = allowed & ~(world.turn[mask] if hit[1] else mask) == 0
                    elif hit is not None:
                        echoed[key] = None
                rest = None if None in echoed.values() else not any(echoed.values())
                out.extend(((("reading", reading), ("says", (reading, follows, key, echoed.get(key, rest)))), option)
                           for option, key in options)
            self._proposed[case] = out
        return self._proposed[case]

    @staticmethod
    def made(part: Part) -> tuple[Hashable, ...]:
        """A reading is made of its world and each frame's meaning; a tie of the world, what follows and the
        answer, and of whether it agrees with the echo."""
        if part[0] == "reading":
            name, meant = part[1]  # type: ignore[misc]
            return (("world", name), *(("means", name, frame, meaning) for frame, meaning in meant))
        (name, _), follows, key, agrees = part[1]  # type: ignore[misc]
        return (("ties", name, follows, key), *(() if agrees is None else (("echo", agrees),)))

    def learn(self, shown: Iterable[tuple[Question, str]]) -> int:
        """Read the questions shown and learn from their answers. Gives how many of them some reading reached."""
        shown = list(shown)
        for question, _ in shown:
            self.read(question)
        return self.learner.learn([(self.case(question), answer) for question, answer in shown])

    def says(self, question: Question) -> str | None:
        """The answer with the most belief behind it, or ``None`` where no reading gives one."""
        said = self.learner.says(self.case(question))
        return said if isinstance(said, str) else None
