"""A reader learned from sentences alone.

Over the questions read, each word is counted by the questions it occurs in. The words of a frame recur from
question to question and the names of things do not, so the counts fall in two heaps; the cut between them is the
one that leaves the least spread, in the logs of the counts, within the heaps. A sentence is then its things, in
order, and its frame with a place left for each. No answer is used and no threshold is given.

Which words recur is a fact about the place questions come from: a name rare in one place may be a common word
of another, and counts pooled over both let the larger place decide for the smaller. So there is a reader for
each place (``Readers``); the place is whatever the caller names, and unnamed, all questions are of one place.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Sequence
from math import exp, log


def words(sentence: str) -> list[str]:
    """The words of a sentence, in lower case."""
    return re.findall(r"[a-z]+", sentence.lower())


class Frames:
    """Which words are a frame and which are things, from the sentences of the questions read."""

    def __init__(self) -> None:
        self.met: Counter[str] = Counter()
        self.read = 0
        self._cut: int | None = None

    def take(self, sentences: Iterable[str]) -> None:
        """One question's sentences: each of its words is counted once."""
        self.met.update({word for sentence in sentences for word in words(sentence)})
        self.read += 1
        self._cut = None

    def cut(self) -> int:
        """The count at and under which a word is a thing."""
        if self._cut is None:
            logs = sorted(log(count) for count in self.met.values())
            total, squares = sum(logs), sum(one * one for one in logs)
            best, low, low_squares, self._cut = None, 0.0, 0.0, 0
            for at in range(1, len(logs)):
                low += logs[at - 1]
                low_squares += logs[at - 1] ** 2
                if logs[at] == logs[at - 1]:
                    continue
                spread = (low_squares - low * low / at) + (squares - low_squares - (total - low) ** 2 / (len(logs) - at))
                if best is None or spread < best:
                    best, self._cut = spread, round(exp(logs[at - 1]))
        return self._cut

    def thing(self, word: str) -> bool:
        """Whether a word is taken for the name of a thing; a word never met is."""
        return self.met[word] <= self.cut()

    def split(self, sentence: str) -> tuple[tuple[str, ...], str]:
        """The things of a sentence in order, and its frame with ``_`` where each stood."""
        found = words(sentence)
        return tuple(word for word in found if self.thing(word)), " ".join("_" if self.thing(word) else word for word in found)


class Readers:
    """A reader for each place questions come from."""

    def __init__(self) -> None:
        self.of: defaultdict[Hashable, Frames] = defaultdict(Frames)
        self.place: dict[Hashable, Hashable] = {}

    def take(self, question: tuple[Sequence[str], str, Sequence[str]], source: Hashable = None) -> None:
        """One question, its lines, the sentence asking and its answers, read in its place."""
        self.place[question] = source
        self.of[source].take([*question[0], question[1], *question[2]])

    def at(self, question: Hashable) -> Frames:
        """The reader of the place a question was read in; of a question never read, that of no named place."""
        return self.of[self.place.get(question)]
