"""What follows from a question's lines, with nothing told of what its sentences mean.

A question is its lines, the sentence asking, and the answers offered. The reader (``frames``) splits each sentence
into things and a frame. A reading is a world and, for each frame of the question's lines, a meaning in that
world; under a reading the world says what follows of the two things asked about, and a table of the reading's
own says which answer goes with that.

Before any answer, the questions read sift the readings (``sift``) of the worlds written in ``worlds`` and of
every world ``found`` gives. The readings offered are those the sifting left; where it says nothing, because
the lines read make too few rings to contradict anything or there are too many readings to try, they are all
the readings in the worlds written out, or, where the frames are too many for that and their words fall into
axes, the reading by axes that the answers so far fit best (``beside``). Which holds, and its table, are learned
from answers by the core's
``nca.learning.signs.Signed``: the signs of a question are its words, a reading is kept whole and starts from
pieces (its world, each frame's meaning), and its table is counted under it. A way of answering has a third
part, the echo: that an answer worded like a frame read is right when that frame's meaning follows of the two
things asked about, and an answer worded like no frame when none of those do; where the reading gives that
frame no meaning, or the echo would say the same of every answer offered, it says nothing. An answer that only
names one of the two things is taken as the line most like the sentence asking with that thing first, and that
echo is a part of its own kind that names the frame it is said of, starting from what naming did before. How far
an echo is to be trusted is learned like any part, so what one kind of question taught is there for the next.

A question whose answers are statements of their own things is laid out instead (``arranged``): its readings are
a row or groups with a meaning for each frame, every arrangement is tried, and the same echo says whether an
answer must hold or could.

Where no reading gives an answer, the answers offered are weighed by their look (``marks``), with weights
learned from the same answered questions.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from functools import cache
from itertools import product
from math import ceil, log, prod, sqrt
from random import Random

from nca.learning.signs import Part, Signed, Way

from .arranged import Arranger, Laid, Layout, groups, laid, simple
from .arranged import row as rows
from .beside import Beside, Same, fitted
from .found import bound, found, row
from .frames import Frames, words
from .joined import Joins, Leaf, Node, Truth, parse
from .listed import Line, Listed, lines, listed, tells
from .listed import ways as listings
from .marks import Weigher
from .pieces import first, made
from .sift import Reading, apart, left
from .worlds import Meaning, World, worlds

Question = tuple[tuple[str, ...], str, tuple[str, ...]]
Statement = tuple[str, str, str]
Pair = tuple[str, str]
Case = tuple[tuple[Statement, ...], Pair, tuple[tuple[str, str], ...], tuple[tuple[str, Statement, Statement], ...], tuple[Pair, ...]]


@cache
def _bound() -> dict[str, World]:
    return bound()


class Reasoner:
    """Reads questions, learns from answers what their frames mean, and answers new ones.

    ``hold`` is how many cases a start counts for in the learner; ``most`` is how many readings of one question a
    world may offer, where the questions read did not sift them, before it is left out of that question; ``kept``
    are the worlds written out, the three of ``worlds()`` unless given; ``tried`` are the worlds the sifting
    tries besides, every one ``found`` gives unless given; ``sample`` is how many pieces of the questions read
    one sifting looks at, at most; ``odds`` is how many times less likely than under the best reading the answers
    so far may be under a reading still offered where the questions read did not sift; ``marks`` gives the
    weigher further marks of a question's answers (see ``Weigher``); ``rare`` is the least share of the
    questions read that must show a frame, and never fewer than three of them, for the frame to be read.
    """

    def __init__(self, hold: float = 5.0, most: int = 3000, kept: dict[str, World] | None = None,
                 tried: dict[str, World] | None = None, sample: int = 400, seed: int = 0, odds: float = 20.0,
                 layouts: Sequence[Layout] | None = None,
                 marks: Callable[[Question], Sequence[Sequence[float]]] | None = None, rare: float = 0.002) -> None:
        self.frames, self.most, self.sample, self.seed, self.odds, self.rare = Frames(), most, sample, seed, odds, rare
        self.worlds = worlds() if kept is None else kept
        self.every = {**(found(known=tuple(self.worlds.values())) if tried is None else tried), **self.worlds}
        self.arranger = Arranger((rows(), groups(2), groups(3)) if layouts is None else layouts, most)
        self.built: dict[str, Beside] = {}
        self.read_: list[Question] = []
        self.taught: list[tuple[Question, str]] = []
        self.joins = Joins()
        self.weigher = Weigher(more=marks)
        self.made = made
        self._trees: dict[Question, Node | None] = {}
        self.hold = hold
        self._signs: dict[Case | Laid | Line, frozenset[str]] = {}
        self._proposed: dict[Case | Laid | Line, list[tuple[Way, Hashable]]] = {}
        self._like: dict[Case, dict[str, tuple[str, bool] | None]] = {}
        self._offered: dict[tuple[str, ...], list[Reading]] = {}
        self._cases: list[Case] | None = None
        self._case: dict[Question, Case] = {}
        self._said: dict[str, list[int]] | None = None
        self._shown: Counter[str] | None = None
        self._laid: list[Laid] | None = None
        self._simple: frozenset[str] | None = None
        self._plain: set[str] | None = None
        self._left: dict[str, list[Reading] | None] | None = None
        self._frames: list[str] = []
        self._seen: set[Question] = set()
        self._sifted: list[tuple[list[str], list[Reading] | None]] | None = None
        self.learner = self._learner()

    def _learner(self) -> Signed[Case | Laid | Line]:
        return Signed(self.propose, lambda case: self._signs[case], made=self.made, first=first, hold=self.hold,
                      under=lambda part: part[1][:2] if part[0] == "says" else None,  # type: ignore[index]
                      lead=lambda part: part[0] not in ("says", "echo", "named"))

    def read(self, question: Question) -> None:
        """Take a question's sentences as text, the answers offered among them; which answer is right is
        neither needed nor used. A question read before is not read again."""
        if question in self._seen:
            return
        self._seen.add(question)
        self.frames.take([*question[0], question[1], *question[2]])
        self.read_.append(question)
        self._sifted = self._left = None
        self._proposed.clear()
        self._like.clear()
        self._offered.clear()
        self._trees.clear()
        self._cases = self._plain = self._laid = self._simple = self._said = self._shown = None
        self._case.clear()

    def case(self, question: Question) -> Case:
        """A question as lines of thing, frame, thing; the two things asked about; and each answer with the frame
        it is written in; and the lines that join two statements, each as the words around them and the two
        statements, where both are written like lines of two things met in the questions read. Any other line
        that does not show two things is left out, and so is a line whose frame too few of the questions
        read show (``bar``): nothing can be learned of it. An answer that only names one of
        the two things asked about is written with the frame of the lines most like the sentence asking and
        ``=``, ``turned`` where it names the second; where several frames are as like, once with each. Last,
        where the sentence asking shows four things, the two pairs it asks about, in order. The case's signs
        are the words of its lines of two things and of four, and of the sentence asking."""
        if question in self._case:
            return self._case[question]
        lines, joined, kept = [], [], []
        for line in question[0]:
            things, frame = self.frames.split(line)
            if len(things) == 2:
                if self.said()[frame] >= self.bar():
                    lines.append((things[0], frame, things[1]))
                    kept.append(line)
            elif len(things) == 4:
                kept.append(line)
                said = frame.split()
                at = [n for n, word in enumerate(said) if word == "_"]
                first, second = " ".join(said[at[0]:at[1] + 1]), " ".join(said[at[2]:at[3] + 1])
                if first in self.plain() and second in self.plain():
                    around = " ".join([*said[:at[0]], "_", *said[at[1] + 1:at[2]], "_", *said[at[3] + 1:]])
                    joined.append((around, (things[0], first, things[1]), (things[2], second, things[3])))
        asked = self.frames.split(question[1])[0]
        pair = (asked[0], asked[-1]) if asked else ("", "")
        options = []
        said = Counter(frame for _, frame, _ in lines)
        asking = set(words(self.frames.split(question[1])[1]))
        for option in question[2]:
            things, frame = self.frames.split(option)
            if frame == "_" and things[0] in pair and said:
                most = max(len(asking & set(words(one))) for one in said)
                options.extend((option, like + (" =" if things[0] == pair[0] else " = turned"))
                               for like in sorted(said) if len(asking & set(words(like))) == most)
            else:
                options.append((option, frame if things in ((), pair) else frame + " turned"))
        also = ((asked[0], asked[1]), (asked[2], asked[3])) if len(asked) == 4 else ()
        case = (tuple(lines), pair, tuple(options), tuple(joined), also)
        self._signs[case] = frozenset(words(" ".join((*kept, question[1]))))
        self._case[question] = case
        return case

    def met(self, question: Question) -> Case | Laid | Listed:
        """A question as the learner meets it: with its answers as arrangements where they are lists
        (``listed``), or laid out where they are statements of their own things (``arranged.laid``), its
        signs the words of the sentence asking; otherwise as a case."""
        shown = listed(question)
        if shown is not None:
            return shown
        found = laid(question, self.frames.split, self.simple())
        if found is None:
            return self.case(question)
        self._signs[found] = frozenset(words(found.asked))
        return found

    def said(self) -> Counter[str]:
        """For each frame, how many of the questions read show it in a line or an answer."""
        if self._shown is None:
            self._shown = Counter(frame for question in self.read_
                                  for frame in {self.frames.split(sentence)[1] for sentence in (*question[0], *question[2])})
        return self._shown

    def bar(self) -> int:
        """How many of the questions read must show a frame for it to be read: three, and the share ``rare``
        of them where that is more. A frame too rare teaches nothing and its readings cost as much as any."""
        return max(3, ceil(self.rare * len(self.read_)))

    def simple(self) -> frozenset[str]:
        """The frames of one or two things, shown by enough of the questions read in a line or an answer
        (``bar``), that are statements by themselves (``arranged.simple``)."""
        if self._simple is None:
            self._simple = simple(frame for frame, count in self.said().items() if count >= self.bar())
        return self._simple

    def plain(self) -> set[str]:
        """The frames of the lines of two things in the questions read."""
        if self._plain is None:
            self._plain = set()
            for question in self.read_:
                for line in question[0]:
                    things, frame = self.frames.split(line)
                    if len(things) == 2:
                        self._plain.add(frame)
        return self._plain

    def held(self, world: World, meant: dict[str, Meaning], case: Case, means: tuple[tuple[str, int], ...] = (),
             of: Pair | None = None) -> int | None:
        """What a case's lines allow of the two things asked about, or of the pair ``of``, under a reading. A line joining two
        statements holds in each way of the two being true or not that its joining allows: ``means`` gives,
        for the words around, a way numbered as in ``joined``; what is allowed is whatever some such way
        allows. Without ``means`` the lines that join are left out."""
        lines, asked, _, joined, _ = case
        asked = asked if of is None else of
        base = [(a, world.meanings[meant[frame]], b) for a, frame, b in lines]
        ways = dict(means)
        mine = [one for one in joined if one[0] in ways and one[1][1] in meant and one[2][1] in meant]
        if not mine:
            return world.allowed(base, asked)
        out = None
        for bits in product(range(4), repeat=len(mine)):
            if not all(ways[around] >> bit & 1 for (around, _, _), bit in zip(mine, bits, strict=True)):
                continue
            more = []
            for (_, first, second), bit in zip(mine, bits, strict=True):
                for n, (a, frame, b) in enumerate((first, second)):
                    mask = world.meanings[meant[frame]]
                    more.append((a, mask if bit >> n & 1 else world.all & ~mask, b))
            got = world.allowed(base + more, asked)
            if got is not None:
                out = got if out is None else out | got
        return out

    def sifted(self) -> list[tuple[list[str], list[Reading] | None]]:
        """The frames said together, group by group, each with the readings the questions read leave for it, or
        ``None`` where they were not sifted. Frames go together when they are said of things some lines join.
        Kept until another question is read."""
        if self._sifted is None:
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
            self._sifted = []
            heads: dict[str, list[str]] = {}
            for frame in sorted(group):
                heads.setdefault(root(frame), []).append(frame)
            under: dict[str, list[list[Statement]]] = {}
            for piece in pieces:
                under.setdefault(root(piece[0][1]), []).append(piece)
            about: dict[str, list[Case]] = {}
            for case in cases:
                if case[0]:
                    about.setdefault(root(case[0][0][1]), []).append(case)
            for head in sorted(heads):
                mine = under.get(head, [])
                if sum(len(piece) for piece in mine) < 3:
                    self._sifted.append((heads[head], None))
                    continue
                rng = Random(self.seed)
                mine = sorted(rng.sample(mine, min(self.sample, len(mine))), key=len, reverse=True)
                asked = about.get(head, [])
                kept = left(self.every, mine, rng, fit=lambda reading, asked=asked: self.telling(reading, asked))
                self._sifted.append((heads[head], kept))
        return self._sifted

    def left(self) -> dict[str, list[Reading] | None]:
        """For each frame, the readings offered for the frames it is said with: those the sifting left, or
        where it says nothing those fitted by axes to the answers so far, or ``None``."""
        if self._left is None:
            self._left, self._frames = {}, sorted(frame for frames, _ in self.sifted() for frame in frames)
            for frames, kept in self.sifted():
                if kept is None:
                    kept = self.beside(frames)
                for frame in frames:
                    self._left[frame] = kept
        return self._left

    def beside(self, frames: Sequence[str]) -> list[Reading] | None:
        """Where the lines sift nothing: the reading of these frames by the axes of their words that the
        questions answered so far fit best (``beside``), in the found worlds, a row long enough for the
        largest of those questions, and the worlds of marks bound side by side; ``None`` where the frames have no axes or nothing is answered yet."""
        mine = set(frames)
        answered = []
        if self._said is None:
            self._said = {}
            for at, (question, _) in enumerate(self.taught):
                for frame in {frame for _, frame, _ in self.case(question)[0]}:
                    self._said.setdefault(frame, []).append(at)
        for question, answer in (self.taught[at] for at in sorted({at for frame in mine for at in self._said.get(frame, ())})):
            lines, asked, _, _, _ = self.case(question)
            if lines and all(frame in mine for _, frame, _ in lines) and laid(question, self.frames.split, self.simple()) is None:
                answered.append((lines, asked, question[2], answer))
        if not answered:
            return None
        things = max(len({thing for a, _, b in lines for thing in (a, b)}) for lines, _, _, _ in answered)
        long = row(min(things, 8))
        world = fitted(frames, {**self.every, long.name: long, **_bound()}, answered)
        if world is None:
            return None
        self.built[world.name] = world
        return [(world.name, Same())]

    def telling(self, reading: Reading, cases: Sequence[Case], most: int = 60) -> bool:
        """Whether the questions read have, under a reading, at least as many outcomes as answers are offered.
        A reading under which every question comes out alike could not tell the answers offered apart,
        whatever goes with what. At most ``most`` questions are looked at."""
        if not cases:
            return True
        name, meant = reading
        world, seen, needed = self.every[name], set(), min(len({option for option, _ in case[2]}) for case in cases)
        for lines, asked, _, _, _ in cases[:most]:
            if all(frame in meant for _, frame, _ in lines):
                allowed = world.allowed([(a, world.meanings[meant[frame]], b) for a, frame, b in lines], asked)
                seen.add(None if allowed is None else world.follows(allowed))
                if len(seen) >= needed:
                    return True
        return False

    def readings(self, kinds: Sequence[str]) -> list[tuple[str, dict[str, Meaning]]]:
        """The readings offered for these frames: those the questions read left, each a meaning for every frame
        said with these, or, where they left none, every meaning for each of these frames in each world written
        out, in every world there is where none is written out and all together do not offer too many, that
        does not offer too many; of those, the
        ones under which the lines of the questions read fail to hold least often (``fails``), within two
        standard errors of the least; of those, the ones under which the questions read with these frames have as many outcomes as answers offered
        (``telling``), where any has; and of those, once some of these questions are answered, the ones
        under which the answers are not ``odds`` times less likely than under the best (``foretells``)."""
        if not kinds:
            return []
        sifted = self.left().get(kinds[0])
        if sifted is not None and all(frame in sifted[0][1] for frame in kinds):
            return list(sifted)
        key = tuple(kinds)
        if key not in self._offered:
            pool = self.worlds
            if not pool and sum(len(world.meanings) ** len(kinds) for world in self.every.values()) <= self.most:
                pool = self.every
            every = [(name, dict(zip(kinds, given, strict=True))) for name, world in pool.items()
                     if len(world.meanings) ** len(kinds) <= self.most for given in product(world.meanings, repeat=len(kinds))]
            cases = [case for case in self.cases() if case[0] and {frame for _, frame, _ in case[0]} <= set(kinds)]
            told = [(case, answer) for case, answer in ((self.case(question), answer) for question, answer in self.taught) if case in cases]
            self._offered[key] = self.narrowed(every, cases, told)
        return self._offered[key]

    def cases(self) -> list[Case]:
        """The questions read, as cases."""
        if self._cases is None:
            self._cases = [self.case(question) for question in self.read_]
        return self._cases

    def narrowed(self, every: Sequence[Reading], cases: Sequence[Case], told: Sequence[tuple[Case, str]]) -> list[Reading]:
        """Of some readings, those the questions read and the answers so far leave: see ``readings``."""
        fails = [self.fails(reading, cases) for reading in every]
        least = min(fails, default=0)
        band = 2 * sqrt(least * (1 - least / max(len(cases[:60]), 1)))
        every = [reading for reading, failed in zip(every, fails, strict=True) if failed <= least + band]
        live = [reading for reading in every if self.telling(reading, cases)] or list(every)
        if len(told) > 1 and live:
            scores = [self.foretells(reading, told) for reading in live]
            live = [reading for reading, score in zip(live, scores, strict=True) if score >= max(scores) - log(self.odds)]
        return live

    @staticmethod
    def alone(case: Case, frame: str) -> Case:
        """A case with the lines of one frame only."""
        return tuple(line for line in case[0] if line[1] == frame), case[1], case[2], (), case[4]

    def apart(self, frame: str) -> list[Reading]:
        """The readings of one frame's lines by themselves, for cases whose frames the questions read did not
        sift: every meaning for the frame in each world written out, or in every world where none is, that
        the questions read with this frame among several, cut down to its lines, and their answers so far
        leave (``narrowed``). Readings that say the same of every such question looked at are one."""
        key = ("", frame)
        if key not in self._offered:
            pool = self.worlds or self.every
            cases = [self.alone(case, frame) for case in self.cases()
                     if len({one for _, one, _ in case[0]}) > 1 and any(one == frame for _, one, _ in case[0])]
            told = [(self.alone(case, frame), answer) for case, answer in ((self.case(question), answer) for question, answer in self.taught)
                    if len({one for _, one, _ in case[0]}) > 1 and any(one == frame for _, one, _ in case[0])]
            first: dict[tuple[object, ...], Reading] = {}
            for name, world in pool.items():
                for given, mask in world.meanings.items():
                    seen = []
                    for lines, asked, _, _, _ in cases[:60]:
                        allowed = world.allowed([(a, mask, b) for a, _, b in lines], asked)
                        seen.append(None if allowed is None else (world.said(allowed, mask), world.said(allowed, mask, True)))
                    first.setdefault(tuple(seen), (name, {frame: given}))
            self._offered[key] = self.narrowed(list(first.values()), cases, told)
        return self._offered[key]

    def fails(self, reading: Reading, cases: Sequence[Case], most: int = 60) -> int:
        """Under how many of the questions read, at most ``most`` looked at, the lines cannot all hold."""
        name, meant = reading
        world = self.every[name]
        return sum(world.allowed([(a, world.meanings[meant[frame]], b) for a, frame, b in lines], asked) is None
                   for lines, asked, _, _, _ in cases[:most] if asked[0] != asked[1])

    def foretells(self, reading: Reading, told: Sequence[tuple[Case, str]]) -> float:
        """The log of the chance a reading gives the answers of answered questions, each from the others, by
        the one way of telling that does best. A reading tells by what follows under it, by what its echo
        says of one frame, or by what it says of every frame together: each way of writing an answer shows a
        mark of each kind. A mark's chance is how
        often, in the other questions, it was the right answer's among the times it was shown, one of each
        counted beforehand; an answer's is the product of its marks' chances over the sum for every answer
        offered."""
        shows: list[tuple[dict[Hashable, dict[str, list[Hashable]]], str, int]] = []
        for case, answer in told:
            marks: dict[Hashable, dict[str, list[Hashable]]] = {}
            for way, option in self.shown(case, reading):
                if isinstance(option, str):
                    echo = way[2]
                    kind = echo[0] if echo[0] == "echo" or echo[1] is None else (echo[0], echo[1][0])  # type: ignore[index]
                    marks.setdefault("follows", {}).setdefault(option, []).append(way[1][1][1:])  # type: ignore[index]
                    marks.setdefault(kind, {}).setdefault(option, []).append(echo)
                    if kind != echo[0]:
                        marks.setdefault(echo[0], {}).setdefault(option, []).append(echo)
            shows.append((marks, answer, len({option for option, _ in case[2]})))
        best = None
        for kind in {kind for marks, _, _ in shows for kind in marks}:
            right: Counter[Hashable] = Counter()
            met: Counter[Hashable] = Counter()
            for marks, answer, _ in shows:
                for option, mine in marks.get(kind, {}).items():
                    met.update(mine)
                    if option == answer:
                        right.update(mine)
            total = 0.0
            for marks, answer, offered in shows:
                mine = marks.get(kind, {})
                if answer not in mine:
                    total -= log(offered)
                    continue
                own = Counter(mark for one in mine.values() for mark in one)
                held = Counter(mine[answer])
                chance = {option: prod((right[mark] - held[mark] * (option == answer) + 1) / (met[mark] - own[mark] + 2) for mark in one)
                          for option, one in mine.items()}
                total += log(chance[answer] / sum(chance.values()))
            best = total if best is None else max(best, total)
        return -log(2) * len(told) if best is None else best

    def shown(self, case: Case, offered: Reading) -> list[tuple[Way, Hashable]]:
        """The ways one reading gives for a case, one for each answer offered and way of writing it; a reading
        under which the lines cannot hold gives one way and no answer. The third part of a way is what the
        echo says: in an answer that names a thing, of which line frame it is said. Where lines of the case
        join two statements, the ways are given once for every way the words around them may join, and that
        way is a fourth part. Where the sentence asking is of several pairs, what follows is what follows of
        each in turn."""
        lines, asked, options, joined, also = case
        name, meant = offered
        if case not in self._like:
            found: dict[str, tuple[str, bool] | None] = {}
            for _, key in options:
                bare = key.removesuffix(" turned")
                if bare.endswith(" ="):
                    found[key] = (bare[:-2], key != bare)
                    continue
                near = sorted((frame for frame in self._frames if set(words(bare)) <= set(words(frame))),
                              key=lambda frame: (len(words(frame)), frame))
                found[key] = (near[0], key != bare) if near else None
            self._like[case] = found
        like = self._like[case]
        world = self.built.get(name) or self.every[name]
        reading = (name, tuple(sorted(meant.items())))
        around = sorted({one[0] for one in joined if one[1][1] in meant and one[2][1] in meant}) if name not in self.built else []
        out: list[tuple[Way, Hashable]] = []
        for given in product(range(16), repeat=len(around)):
            means = tuple(zip(around, given, strict=True))
            joins: tuple[Part, ...] = (("joins", means),) if means else ()
            allowed = self.held(world, meant, case, means) if means else world.allowed(
                [(a, world.meanings[meant[frame]], b) for a, frame, b in lines], asked)
            if allowed is None:
                out.append(((("reading", reading), ("says", (reading, "cannot hold", "")), *joins), None))
                continue
            follows: Hashable = world.follows(allowed)
            if also:
                each = [self.held(world, meant, case, means, pair) for pair in also]
                follows = ("pairs", tuple(None if one is None else world.follows(one) for one in each))
            echoed: dict[str, bool | None] = {}
            for key, hit in like.items():
                if hit is not None and hit[0] in meant:
                    echoed[key] = world.said(allowed, world.meanings[meant[hit[0]]], hit[1])
                elif hit is not None:
                    echoed[key] = None
            rest = None if None in echoed.values() else not any(echoed.values())
            if len(echoed) == len(like) and len(set(echoed.values())) == 1:
                echoed = dict.fromkeys(echoed)
            for option, key in options:
                agrees = echoed.get(key, rest)
                if " =" in key:
                    part: Part = ("named", None if agrees is None else (key.removesuffix(" turned")[:-2], agrees))
                else:
                    part = ("echo", agrees)
                out.append(((("reading", reading), ("says", (reading, follows, key)), part, *joins), option))
        return out

    def propose(self, case: Case | Laid | Line) -> list[tuple[Way, Hashable]]:
        """Every reading offered for the case with, for each answer offered, the way that gives it: the reading
        and the tie of what follows under it to that answer. A reading under which the lines cannot hold gives
        no answer. A question laid out is given its ways by ``arranged``, a line of one whose answers are
        lists by ``listed``."""
        if isinstance(case, Line):
            if case not in self._proposed:
                self._signs[case] = frozenset(case.asked.split())
                self._proposed[case] = listings(case, self.arranger.layouts)
            return self._proposed[case]
        if isinstance(case, Laid):
            if case not in self._proposed:
                if self._laid is None:
                    self._laid = [found for found in (laid(question, self.frames.split, self.simple()) for question in self.read_) if found is not None]
                    self.arranger.take(self._laid)
                self._proposed[case] = self.arranger.ways(case)
            return self._proposed[case]
        if case not in self._proposed:
            kinds = sorted({frame for _, frame, _ in case[0]})
            ways = [way for offered in self.readings(kinds) for way in self.shown(case, offered)]
            sifted = self.left().get(kinds[0]) if kinds else None
            if len(kinds) > 1 and not (sifted is not None and all(frame in sifted[0][1] for frame in kinds)):
                for frame in kinds:
                    alone = self.alone(case, frame)
                    ways += [way for offered in self.apart(frame) for way in self.shown(alone, offered)]
            self._proposed[case] = ways
        return self._proposed[case]

    def tree(self, question: Question) -> Node | None:
        """The sentence asking as a joining of statements (``joined``), or ``None`` where it is none."""
        if question not in self._trees:
            self.left()
            self._trees[question] = parse(question[1], self.frames.thing, self._frames)
        return self._trees[question]

    def settling(self, question: Question) -> Callable[[int], Callable[[Leaf], Truth]]:
        """For a question that joins statements: how a statement is settled from the lines said with its frame,
        as more than half of the readings offered for them have it, those the learner
        trusts under half as much as the most trusted left out. Way 0 reads a statement as an answer is
        read, way 1 as a line."""
        lines = self.case(question)[0]
        together = {frame: n for n, (frames, _) in enumerate(self.sifted()) for frame in frames}

        def settled(way: int) -> Callable[[Leaf], Truth]:
            def under(reading: Reading, statement: Leaf) -> Truth:
                a, frame, b = statement
                name, meant = reading
                mine = [(x, one, y) for x, one, y in lines if together.get(one) == together[frame]]
                if name in self.built:
                    built = self.built[name]
                    held = built.allowed(mine, (a, b))
                    if held is None:
                        return None
                    return True if built.said(held, frame, lined=bool(way)) else False if built.denied(held, frame, lined=bool(way)) else None
                world = self.every[name]
                allowed = world.allowed([(x, world.meanings[meant[one]], y) for x, one, y in mine], (a, b))
                if allowed is None:
                    return None
                mask = world.meanings[meant[frame]]
                return True if world.said(allowed, mask) else False if world.denied(allowed, mask) else None

            def leaf(statement: Leaf) -> Truth:
                offered = self.left().get(statement[1]) or []
                trust = [self.learner.share(("reading", (name, tuple(sorted(meant.items()))))) for name, meant in offered]
                found = [under(reading, statement) for reading, one in zip(offered, trust, strict=True) if 2 * one >= max(trust)]
                return next((truth for truth in (True, False) if 2 * found.count(truth) > len(found)), None)

            return leaf

        return settled

    def learn(self, shown: Iterable[tuple[Question, str]]) -> int:
        """Read the questions shown and learn from their answers, together with those shown before. Gives how
        many of all the questions shown so far some reading reached or the joinings fitted answer rightly."""
        shown = list(shown)
        for question, _ in shown:
            self.read(question)
        self.taught.extend(shown)
        self._left = self._said = None
        self._proposed.clear()
        self._like.clear()
        self._offered.clear()
        self.learner = self._learner()
        plain = [(self.met(question), answer) for question, answer in self.taught if self.tree(question) is None]
        self.arranger.tell((case, answer) for case, answer in plain if isinstance(case, Laid))
        reached = self.learner.learn((one, answer) for case, answer in plain for one in (lines(case) if isinstance(case, Listed) else [case]))
        self.weigher.learn(self.taught)
        joined = [(question, answer) for question, answer in self.taught if self.tree(question) is not None]
        return reached + self.joins.fit([(self.tree(question), self.settling(question), answer) for question, answer in joined], modes=2)  # type: ignore[misc]

    def says(self, question: Question) -> str | None:
        """The answer with the most belief behind it; where no reading gives one, the answer whose look weighs
        most (``marks``); ``None`` where nothing was learned either way."""
        tree = self.tree(question)
        if tree is not None:
            return self.joins.says(tree, self.settling(question))
        case = self.met(question)
        said = self.weighed(case) if isinstance(case, Listed) else self.learner.says(case)
        return said if isinstance(said, str) else self.weigher.says(question)

    def weighed(self, case: Listed, together: bool = True) -> Hashable | None:
        """The answer most believed where the answers are lists, or ``None`` where no line tells some answers
        from others. Each line that tells gives the answers its beliefs, made to sum to one; an answer it
        says nothing of has an even share. The lines hold together, so an answer's belief is the product
        of what the lines give it; without ``together``, the sum."""
        offered = [option for option, _ in case.options]
        behind = dict.fromkeys(offered, 0.0)
        told = False
        for line in lines(case):
            proposed = self.propose(line)
            if not tells(proposed, len(offered)):
                continue
            told = True
            table = self.learner.beliefs({part for way, _ in proposed for part in way}, self._signs[line])
            experts, places = self.learner.gathered(proposed)
            mine = dict.fromkeys(offered, 0.0)
            for (_, option), belief in zip(proposed, self.learner.weighed(experts, places, table), strict=True):
                mine[option] += belief  # type: ignore[index]
            whole = sum(mine.values())
            for option in offered:
                share = mine[option] / whole if whole > 0 and mine[option] > 0 else 1 / len(offered)
                behind[option] += log(share) if together else share
        return max(offered, key=lambda option: (behind[option], option)) if told else None
