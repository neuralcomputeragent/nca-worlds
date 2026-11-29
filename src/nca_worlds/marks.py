"""Answers weighed by their look, where nothing read gives an answer.

An answer offered has marks that need no reading: how long it is beside the others, how many of its words the
question's own sentences hold, how like the other answers it is, where its number lies among theirs, and which
common words it uses. Which marks go with being right is learned from answered questions: each mark has a
weight, an answer's score is the sum of its marks' weights, and the weights are those under which the right
answers of the questions shown are likeliest among the answers offered, held back from growing without cause.
A mark is always measured against the other answers of the same question, so no answer gains by what all share.

Nothing here is given a list of words: the words used are the commonest in the questions shown.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

from .frames import words

Question = tuple[tuple[str, ...], str, tuple[str, ...]]
MEASURED = 11


def _spread(values: Sequence[float]) -> list[float]:
    """Values as how far each lies from their mean, in their own spread; all nought where they do not differ."""
    found = np.array(values, dtype=float)
    wide = found.std()
    return [0.0] * len(values) if wide < 1e-12 else list((found - found.mean()) / wide)


def measured(question: Question, rare: dict[str, float] | None = None) -> list[list[float]]:
    """For each answer offered, its measured marks against the others: letters, words, the share of its words
    that the question's sentences hold, the words they do not hold, how like the other answers its words are,
    its number where most answers show one, how far that number lies from the middle, whether it shows
    one; and the share of its words held by the question's sentences with each word counted by how rare it
    is (``rare``), by the last line, and by the sentence asking."""
    lines, asked, options = question
    told = set(words(" ".join((*lines, asked))))
    last, ask = set(words(lines[-1] if lines else "")), set(words(asked))
    bags = [set(words(option)) for option in options]
    rare = rare or {}

    def weight(bag: set[str]) -> float:
        return sum(rare.get(word, 1.0) for word in bag)
    alike = []
    for at, bag in enumerate(bags):
        others = [len(bag & other) / max(len(bag | other), 1) for n, other in enumerate(bags) if n != at]
        alike.append(sum(others) / max(len(others), 1))
    numbers = [re.search(r"-?\d+(?:\.\d+)?", option.replace(",", "")) for option in options]
    shown = [float(found.group()) if found else None for found in numbers]
    most = sum(one is not None for one in shown) > len(options) / 2
    middle = float(np.median([one for one in shown if one is not None])) if most else 0.0
    value = _spread([middle if one is None else one for one in shown]) if most else [0.0] * len(options)
    columns = [
        _spread([len(option) for option in options]),
        _spread([len(words(option)) for option in options]),
        _spread([len(bag & told) / max(len(bag), 1) for bag in bags]),
        _spread([len(bag - told) for bag in bags]),
        _spread(alike),
        value,
        _spread([abs(one) for one in value]),
        _spread([float(one is not None) for one in shown]),
        _spread([weight(bag & told) / max(weight(bag), 1e-9) for bag in bags]),
        _spread([len(bag & last) / max(len(bag), 1) for bag in bags]),
        _spread([len(bag & ask) / max(len(bag), 1) for bag in bags]),
    ]
    return [[column[at] for column in columns] for at in range(len(options))]


class Weigher:
    """Learns from answered questions which marks of an answer go with being right, and picks by them.

    ``most`` is how many of the commonest words of the answers are marks; ``rounds`` is how often the weights
    are moved; ``back`` holds them back (a larger one, more). ``more`` gives further marks of a question's
    answers, the same number for every answer of every question; they are weighed like the others.

    Questions that offer one same answer, word for word, are a family where at least ``family`` of the
    questions shown offer it. A family has weights of its own, fitted to its questions and held back toward
    the weights of all questions together, not toward nought; a question of no family is weighed by those.
    """

    def __init__(self, most: int = 300, rounds: int = 200, back: float = 1.0,
                 more: Callable[[Question], Sequence[Sequence[float]]] | None = None, family: int = 100) -> None:
        self.most, self.rounds, self.back, self.more, self.family = most, rounds, back, more, family
        self.used: dict[str, int] = {}
        self.rare: dict[str, float] = {}
        self.weights: np.ndarray | None = None
        self.offered: dict[str, int] = {}
        self.own: dict[str, np.ndarray] = {}

    def marks(self, question: Question) -> np.ndarray:
        """A row of marks for each answer offered: the measured ones, then a common word each, less its share
        among the answers offered, then any further ones (``more``)."""
        base = measured(question, self.rare)
        wide = MEASURED + len(self.used)
        further = np.zeros((len(question[2]), 0)) if self.more is None else np.asarray(self.more(question), dtype=float)
        out = np.zeros((len(question[2]), wide + further.shape[1]))
        for at, option in enumerate(question[2]):
            out[at, :MEASURED] = base[at]
            for word in set(words(option)):
                if word in self.used:
                    out[at, MEASURED + self.used[word]] = 1.0
        out[:, MEASURED:wide] -= out[:, MEASURED:wide].mean(axis=0)
        out[:, wide:] = further
        return out

    def of(self, question: Question) -> str | None:
        """The family of a question: of its answers that mark a family, the one the most questions offered."""
        return max((option for option in question[2] if option in self.offered), key=lambda option: (self.offered[option], option), default=None)

    def fitted(self, shown: Sequence[tuple[Question, str]], toward: np.ndarray | None = None) -> np.ndarray:
        """The weights under which the right answers of the questions shown are likeliest among the answers
        offered, less what holds them back toward ``toward`` (nought where none is given), found by stepping
        uphill from there."""
        wide, size = max(len(question[2]) for question, _ in shown), len(shown)
        first = self.marks(shown[0][0])
        table = np.zeros((size, wide, first.shape[1]))
        there = np.zeros((size, wide), dtype=bool)
        right = np.zeros(size, dtype=int)
        for n, (question, answer) in enumerate(shown):
            row = self.marks(question) if n else first
            table[n, :len(row)], there[n, :len(row)], right[n] = row, True, question[2].index(answer)
        rows = np.arange(size)
        aim = table[rows, right].sum(axis=0)
        start = np.zeros(table.shape[2]) if toward is None else toward

        def fit(weights: np.ndarray) -> tuple[float, np.ndarray]:
            scores = np.where(there, table @ weights, -np.inf)
            scores = scores - scores.max(axis=1, keepdims=True)
            chance = np.exp(scores)
            total = chance.sum(axis=1, keepdims=True)
            off = weights - start
            likely = float((scores[rows, right] - np.log(total[:, 0])).sum() - 0.5 * self.back * off @ off) / size
            return likely, (aim - np.einsum("nk,nkf->f", chance / total, table) - self.back * off) / size

        weights, step = start.copy(), 1.0
        likely, slope = fit(weights)
        for _ in range(self.rounds):
            tried, onward = fit(weights + step * slope)
            if tried > likely:
                weights, likely, slope, step = weights + step * slope, tried, onward, step * 1.5
            else:
                step /= 2
                if step < 1e-6:
                    break
        return weights

    def learn(self, shown: Sequence[tuple[Question, str]]) -> None:
        """Set the weights anew from all the questions shown, each with its right answer: those of all
        together, then those of each family."""
        shown = [(question, answer) for question, answer in shown if answer in question[2] and len(question[2]) > 1]
        self.weights, self.offered, self.own = None, {}, {}
        if not shown:
            return
        count: Counter[str] = Counter(word for question, _ in shown for option in question[2] for word in set(words(option)))
        self.used = {word: n for n, (word, _) in enumerate(count.most_common(self.most))}
        met: Counter[str] = Counter(word for question, _ in shown for word in set(words(" ".join((*question[0], question[1], *question[2])))))
        self.rare = {word: float(np.log(len(shown) / held)) for word, held in met.items()}
        self.weights = self.fitted(shown)
        often: Counter[str] = Counter(option for question, _ in shown for option in set(question[2]))
        self.offered = {option: held for option, held in often.items() if held >= self.family > 0}
        mine: dict[str, list[tuple[Question, str]]] = {}
        for question, answer in shown:
            name = self.of(question)
            if name is not None:
                mine.setdefault(name, []).append((question, answer))
        self.own = {name: self.fitted(found, self.weights) for name, found in mine.items() if len(found) >= self.family}

    def says(self, question: Question) -> str | None:
        """The answer whose marks weigh most, or ``None`` where nothing was learned or nothing is offered."""
        if self.weights is None or not question[2]:
            return None
        weights = self.own.get(self.of(question) or "", self.weights)
        return question[2][int(np.argmax(self.marks(question) @ weights))] if weights.any() else None
