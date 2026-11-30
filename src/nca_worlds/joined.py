"""Questions that join statements: each statement is settled in its own world, and what the joining words do with
what is settled is learned from answers.

The sentence asking may hold statements in brackets, each written like a line, and brackets around several of
them with words between. A statement is true where its meaning follows from the lines of its own kind, false
where its meaning cannot hold with them, and open otherwise. The words around bracketed parts are a joining; a
joining of one or two parts may mean any way of making one truth from one or two, and where a part is open the
whole is true or false only if it is so whichever way the part falls. Which way each joining means, and which
answer goes with true, false and open, are those that fit the most answered questions. Few answers leave many
such assignments, and none of them is to be believed over another: a new question gets the answer that most of
them give. Nothing here knows any joining word.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import product
from math import prod

import numpy as np

Leaf = tuple[str, str, str]
Node = tuple[str, tuple["Node | Leaf", ...]]
Truth = bool | None
Settling = Callable[[int], Callable[[Leaf], Truth]]


def parse(sentence: str, thing: Callable[[str], bool], frames: Sequence[str]) -> Node | None:
    """The sentence as a joining of bracketed parts down to statements; ``None`` where it has no brackets or a
    bracket holds neither parts nor a statement written like a line."""
    found = re.findall(r"[a-z]+|[()]", sentence.lower())
    at = 0

    def group(top: bool) -> Node | Leaf | None:
        nonlocal at
        said: list[str] = []
        parts: list[Node | Leaf] = []
        while at < len(found) and found[at] != ")":
            if found[at] == "(":
                at += 1
                inner = group(False)
                if inner is None or at >= len(found):
                    return None
                at += 1
                parts.append(inner)
                said.append("_")
            else:
                said.append(found[at])
                at += 1
        if parts:
            return parts[0] if not top and len(parts) == 1 and said == ["_"] else (" ".join(said), tuple(parts))
        things = [word for word in said if thing(word)]
        frame = " ".join("_" if thing(word) else word for word in said)
        return (things[0], frame, things[1]) if not top and len(things) == 2 and frame in frames else None

    whole = group(True)
    return whole if whole is not None and at == len(found) and len(whole) == 2 else None  # type: ignore[return-value]


def joinings(node: Node | Leaf) -> list[tuple[str, int]]:
    """Every joining in a tree, with how many parts it joins."""
    if len(node) == 3:
        return []
    return [(node[0], len(node[1])), *(one for part in node[1] for one in joinings(part))]


def settle(node: Node | Leaf, leaf: Callable[[Leaf], Truth], means: dict[str, int], strip: frozenset[str]) -> Truth:
    """What a tree comes to: a joining of so many parts means the way numbered in ``means``, whose bit ``n`` is
    what it makes of the parts read as the bits of ``n``."""
    if len(node) == 3:
        return leaf(node)  # type: ignore[arg-type]
    way = means[" ".join(word for word in node[0].split() if word not in strip)]
    parts = [settle(part, leaf, means, strip) for part in node[1]]
    seen = set()
    for filled in product(*([one] if one is not None else [False, True] for one in parts)):
        seen.add(bool(way >> sum(bit << n for n, bit in enumerate(filled)) & 1))
    return seen.pop() if len(seen) == 1 else None


class Joins:
    """What the joinings mean and which answer goes with true, false and open, fitted to answered questions.

    The words that every sentence asking shares say nothing and are left out of a joining's name; that holds
    among the questions of one place, so the reasoner keeps a fit for each place questions come from.
    Every assignment of a way to each joining is scored by how many answered questions it fits, and those that
    fit the most answer a new question together, each with one voice. Where the assignments are more than
    ``most``, one that fits best is found by changing one joining at a time and answers alone."""

    def __init__(self, most: int = 1 << 16) -> None:
        self.most = most
        self.sizes: dict[str, int] = {}
        self.answers: list[str] = []
        self.best: np.ndarray | None = None
        self.goes: np.ndarray | None = None
        self.means: dict[str, int] = {}
        self.answer: dict[Truth, str] = {}
        self.strip: frozenset[str] = frozenset()
        self.mode = 0

    def table(self, tree: Node, leaf: Callable[[Leaf], Truth]) -> np.ndarray | None:
        """What a tree comes to under every assignment (0 false, 1 true, 2 open): an axis for each joining
        fitted, of length one for those the tree has not; ``None`` where the tree has a joining never met."""
        own = sorted({" ".join(word for word in said.split() if word not in self.strip) for said, _ in joinings(tree)})
        if any(name not in self.sizes for name in own):
            return None
        truths: dict[Leaf, Truth] = {}

        def known(statement: Leaf) -> Truth:
            if statement not in truths:
                truths[statement] = leaf(statement)
            return truths[statement]

        out = np.empty([size if name in own else 1 for name, size in self.sizes.items()], dtype=np.int8)
        for ways in product(*(range(self.sizes[name]) for name in own)):
            means = dict(zip(own, ways, strict=True))
            truth = settle(tree, known, means, self.strip)
            out[tuple(means.get(name, 0) for name in self.sizes)] = 2 if truth is None else int(truth)
        return out

    def fit(self, asked: Sequence[tuple[Node, Settling, str]], modes: int = 1) -> int:
        """Fit to trees with their answers; each comes with its settling of statements, one for every way
        statements may be read. Gives how many of them the fit answers rightly."""
        self.best = self.goes = None
        if not asked:
            return 0
        tops = [set(tree[0].split()) for tree, _, _ in asked]
        self.strip = frozenset(set.intersection(*tops) - {"_"}) if len(tops) > 1 else frozenset()
        arity: dict[str, int] = {}
        for tree, _, _ in asked:
            for said, parts in joinings(tree):
                arity[" ".join(word for word in said.split() if word not in self.strip)] = parts
        names = sorted(arity)
        if any(parts > 2 for parts in arity.values()):
            return 0
        self.sizes = {name: 1 << (1 << arity[name]) for name in names}
        if prod(self.sizes.values()) > self.most:
            return self.climbed(asked, names, arity, modes)
        self.answers = sorted({answer for _, _, answer in asked})
        best = -1
        for mode in range(modes):
            counts = np.zeros((3, len(self.answers), *self.sizes.values()), dtype=np.int32)
            for tree, settling, answer in asked:
                table = self.table(tree, settling(mode))
                for truth in range(3):
                    counts[truth, self.answers.index(answer)] += table == truth
            most = counts.max(axis=1)
            score = most.sum(axis=0)
            if int(score.max()) > best:
                best, self.mode = int(score.max()), mode
                self.best, self.goes = score == best, np.where(most > 0, counts.argmax(axis=1), -1)
        return best

    def climbed(self, asked: Sequence[tuple[Node, Settling, str]], names: Sequence[str], arity: dict[str, int], modes: int) -> int:
        """One assignment that fits best, found from sixteen starts by changing one joining at a time."""
        best = -1
        for mode in range(modes):
            leaves = [(tree, settling(mode), answer) for tree, settling, answer in asked]
            memo: dict[tuple[int, ...], tuple[int, dict[Truth, str]]] = {}

            def score(ways: Sequence[int], leaves: list[tuple[Node, Callable[[Leaf], Truth], str]] = leaves,
                      memo: dict[tuple[int, ...], tuple[int, dict[Truth, str]]] = memo) -> tuple[int, dict[Truth, str]]:
                key = tuple(ways)
                if key not in memo:
                    means = dict(zip(names, ways, strict=True))
                    met: dict[Truth, Counter[str]] = {}
                    for tree, leaf, answer in leaves:
                        met.setdefault(settle(tree, leaf, means, self.strip), Counter())[answer] += 1
                    memo[key] = (sum(max(one.values()) for one in met.values()),
                                 {truth: one.most_common(1)[0][0] for truth, one in met.items()})
                return memo[key]

            for start in range(16):
                ways = [start & ((1 << (1 << arity[name])) - 1) for name in names]
                improved = True
                while improved:
                    improved = False
                    for n, name in enumerate(names):
                        for way in range(1 << (1 << arity[name])):
                            trial = [*ways[:n], way, *ways[n + 1:]]
                            if score(trial)[0] > score(ways)[0]:
                                ways, improved = trial, True
                if score(ways)[0] > best:
                    best, self.mode = score(ways)[0], mode
                    self.means, self.answer = dict(zip(names, ways, strict=True)), score(ways)[1]
        return best

    def says(self, tree: Node, settling: Settling) -> str | None:
        """The answer for a tree, or ``None`` where a joining of it was never met or nothing was fitted."""
        if self.best is None or self.goes is None:
            try:
                return self.answer.get(settle(tree, settling(self.mode), self.means, self.strip))
            except KeyError:
                return None
        table = self.table(tree, settling(self.mode))
        if table is None:
            return None
        goes = np.where(table == 0, self.goes[0], np.where(table == 1, self.goes[1], self.goes[2]))
        votes = np.bincount(goes[self.best & (goes >= 0)], minlength=len(self.answers))
        return self.answers[int(votes.argmax())] if votes.any() else None
