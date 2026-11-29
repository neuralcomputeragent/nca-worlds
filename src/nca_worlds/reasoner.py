"""What follows from a question's lines, with nothing told of what its sentences mean.

A question is its lines, the sentence asking, and the answers offered. The reader (``frames``) splits each sentence
into things and a frame. A reading is a world (``worlds``) and, for each frame of the question's lines, a meaning in
that world; under a reading the world says what follows of the two things asked about, and a table of the reading's
own says which answer goes with that. Which reading holds, and its table, are learned from questions with their
answers by the core's ``nca.learning.signs.Signed``: the signs of a question are its words, a reading is kept whole
and starts from pieces (its world, each frame's meaning), and its table is counted under it.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable
from itertools import product

from nca.learning.signs import Part, Signed, Way

from .frames import Frames, words
from .worlds import World, worlds

Question = tuple[tuple[str, ...], str, tuple[str, ...]]
Case = tuple[tuple[tuple[str, str, str], ...], tuple[str, str], tuple[tuple[str, str], ...]]


class Reasoner:
    """Reads questions, learns from answers what their frames mean, and answers new ones.

    ``hold`` is how many cases a start counts for in the learner; ``most`` is how many readings of one question a
    world may offer before it is left out of that question; ``kept`` are the worlds, the three of ``worlds()``
    unless given.
    """

    def __init__(self, hold: float = 5.0, most: int = 3000, kept: dict[str, World] | None = None) -> None:
        self.frames, self.most = Frames(), most
        self.worlds = worlds() if kept is None else kept
        self._signs: dict[Case, frozenset[str]] = {}
        self._proposed: dict[Case, list[tuple[Way, Hashable]]] = {}
        self.learner: Signed[Case] = Signed(self.propose, lambda case: self._signs[case], made=self.made, hold=hold,
                                            under=lambda part: part[1][:2] if part[0] == "says" else None)  # type: ignore[index]

    def read(self, question: Question) -> None:
        """Take a question's sentences as text, the answers offered among them; which answer is right is
        neither needed nor used."""
        self.frames.take([*question[0], question[1], *question[2]])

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

    def propose(self, case: Case) -> list[tuple[Way, Hashable]]:
        """Every reading of the case with, for each answer offered, the way that gives it: the reading and the tie
        of what follows under it to that answer. A reading under which the lines cannot hold gives no answer."""
        if case not in self._proposed:
            lines, asked, options = case
            kinds = sorted({frame for _, frame, _ in lines})
            out: list[tuple[Way, Hashable]] = []
            for name, world in self.worlds.items():
                if len(world.meanings) ** len(kinds) > self.most:
                    continue
                for given in product(world.meanings, repeat=len(kinds)):
                    meant = dict(zip(kinds, given, strict=True))
                    reading = (name, tuple(meant.items()))
                    allowed = world.allowed([(a, world.meanings[meant[frame]], b) for a, frame, b in lines], asked)
                    if allowed is None:
                        out.append(((("reading", reading), ("says", (reading, "cannot hold", ""))), None))
                        continue
                    follows = world.follows(allowed)
                    out.extend(((("reading", reading), ("says", (reading, follows, key))), option) for option, key in options)
            self._proposed[case] = out
        return self._proposed[case]

    @staticmethod
    def made(part: Part) -> tuple[Hashable, ...]:
        """A reading is made of its world and each frame's meaning; a tie of the world, what follows and the answer."""
        if part[0] == "reading":
            name, meant = part[1]  # type: ignore[misc]
            return (("world", name), *(("means", name, frame, meaning) for frame, meaning in meant))
        (name, _), follows, key = part[1]  # type: ignore[misc]
        return (("ties", name, follows, key),)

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
