"""Sentences read into things and frames, and what follows from them worked out in small worlds, as an expert for
the Elisa agent.

A question is text: its lines, one a line; then the sentence asking, after ``? ``; then each answer offered, after
``- ``; and, where it is shown with its answer, the answer after ``= ``::

    dorn outranks veek
    veek outranks lumo
    ? does dorn outrank lumo
    - yes
    - no
    - not told
    = yes

Questions are parted by empty lines. ``worlds/what-follows`` is shown questions with their answers and gives, for
each question asked, one of its answers. Nothing here is told what any sentence means.
"""
from __future__ import annotations

from nca.abi import Contract, Manifest, seq_type
from nca.objects import Composite, Constructor, Primitive, Ref, Store

from .reasoner import Question, Reasoner

SHOWN = Constructor("worlds.shown", "1", 0, "Questions with their answers, as text: lines, the asking after '? ', answers offered after '- ', the answer after '= '; parted by empty lines.")
ASK = Constructor("worlds.ask", "1", 0, "One question as text: lines, the asking after '? ', answers offered after '- '.")
ANSWER = Constructor("worlds.answer", "1", 0, "One of the answers offered; empty where none was found.")
CONTRACT = Contract((SHOWN.type(), seq_type(ASK.type())), seq_type(ANSWER.type()))
WHAT_FOLLOWS = Manifest("worlds/what-follows", "1", CONTRACT)


def question(text: str) -> tuple[Question, str | None]:
    """A question read from text, and its answer where one is given."""
    lines: list[str] = []
    options: list[str] = []
    asked, answer = "", None
    for line in text.strip().splitlines():
        line = line.strip()
        if line.startswith("? "):
            asked = line[2:]
        elif line.startswith("- "):
            options.append(line[2:])
        elif line.startswith("= "):
            answer = line[2:]
        elif line:
            lines.append(line)
    if not asked or not options:
        raise ValueError(f"a question has a line after '? ' and answers after '- ': {text!r}")
    return (tuple(lines), asked, tuple(options)), answer


class WhatFollows:
    """One of the answers offered for each question asked, by what was learned from the questions shown."""

    manifest = WHAT_FOLLOWS

    def invoke(self, shown: str, asks: tuple[str, ...]) -> tuple[str, ...]:
        reasoner = Reasoner()
        taught = [question(text) for text in shown.split("\n\n") if text.strip()]
        asked = [question(text)[0] for text in asks]
        for one in asked:
            reasoner.read(one)
        reasoner.learn([(one, answer) for one, answer in taught if answer is not None])
        found = [reasoner.says(one) for one in asked]
        if not any(said is not None for said in found):
            raise LookupError("nothing asked here could be answered from the questions shown")
        return tuple(said or "" for said in found)


def contribute(store: Store) -> Ref:
    items = (SHOWN, ASK, ANSWER, Primitive(WHAT_FOLLOWS, f"{__name__}:{WhatFollows.__name__}", {}))
    return store.put(Composite("worlds", "1", tuple(store.put(one) for one in items)))
