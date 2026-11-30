"""The small worlds, the reader and the reasoner on made-up sentences: no puzzle of any published set is here."""
from __future__ import annotations

from random import Random

from nca.objects import Store

from nca_worlds import WhatFollows, contribute, question
from nca_worlds.frames import Frames
from nca_worlds.reasoner import Question, Reasoner
from nca_worlds.worlds import worlds

WORLDS = worlds()
SOUNDS = ("ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu", "ra", "se", "ti", "vo", "zu")


def name(rng: Random) -> str:
    return "".join(rng.choice(SOUNDS) for _ in range(3))


def ranked(rng: Random, names: list[str] | None = None) -> tuple[Question, str]:
    """Four things in a row, told pair by pair one way or the other; two of them asked about, or one off the row.
    The things are named afresh, or by ``names`` where given."""
    things: list[str] = []
    while len(things) < 5:
        made = name(rng) if names is None else rng.choice(names)
        if made not in things:
            things.append(made)
    lines = []
    for upper, lower in zip(things, things[1:4], strict=False):
        lines.append(f"{upper} outranks {lower}" if rng.random() < 0.5 else f"{lower} trails {upper}")
    lines.append(f"{things[4]} trails {things[0]}")
    rng.shuffle(lines)
    a, b = rng.sample(range(5), 2)
    answer = "not told" if 4 in (a, b) and 0 not in (a, b) else "yes" if (a < b or b == 4) and a != 4 else "no"
    return (tuple(lines), f"does {things[a]} outrank {things[b]}", ("yes", "no", "not told")), answer


def text(asked: Question, answer: str | None = None) -> str:
    lines = [*asked[0], "? " + asked[1], *("- " + option for option in asked[2])]
    return "\n".join(lines + (["= " + answer] if answer is not None else []))


def test_the_kinds_of_pair_and_the_meanings_are_worked_out_from_the_values() -> None:
    assert [len(WORLDS[one].kinds) for one in ("marks", "ranks", "sets")] == [2, 3, 8]
    assert [len(WORLDS[one].meanings) for one in ("marks", "ranks", "sets")] == [2, 4, 6]


def test_what_follows_in_ranks_is_carried_along_a_row_and_is_open_off_it() -> None:
    world = WORLDS["ranks"]
    under, not_under = world.meanings["under", False, True], world.meanings["under", False, False]
    names = list(world.meanings)
    follows = world.follows(world.allowed([("a", under, "b"), ("b", under, "c")], ("a", "c")) or 0)
    assert follows[names.index(("under", False, True))] and not follows[names.index(("under", True, True))]
    loose = world.follows(world.allowed([("a", not_under, "b"), ("b", under, "c")], ("a", "c")) or 0)
    assert not any(loose[names.index(one)] for one in (("under", False, True), ("under", True, True)))
    assert world.allowed([("a", under, "b"), ("b", under, "a")], ("a", "b")) is None


def test_what_follows_in_sets_is_what_holds_of_every_arrangement_the_empty_one_among_them() -> None:
    world, names = WORLDS["sets"], list(WORLDS["sets"].meanings)
    within, apart = world.meanings["within", False, True], world.meanings["apart", False, True]
    meet = world.meanings["apart", False, False]
    follows = world.follows(world.allowed([("a", within, "b"), ("b", apart, "c")], ("a", "c")) or 0)
    assert follows[names.index(("apart", False, True))]
    weak = world.follows(world.allowed([("a", within, "b"), ("b", within, "c")], ("a", "c")) or 0)
    assert weak[names.index(("within", False, True))] and not weak[names.index(("apart", False, False))]
    some = world.follows(world.allowed([("a", meet, "b"), ("b", within, "c")], ("a", "c")) or 0)
    assert some[names.index(("apart", False, False))]


def test_the_reader_tells_names_from_the_words_of_a_frame_by_reading_alone() -> None:
    rng, reader = Random(1), Frames()
    for _ in range(30):
        asked, _ = ranked(rng)
        reader.take([*asked[0], asked[1]])
    assert reader.split("mikale outranks zupuno") == (("mikale", "zupuno"), "_ outranks _")
    assert reader.split("does bafigo outrank tivose") == (("bafigo", "tivose"), "does _ outrank _")


def test_what_the_frames_mean_is_learned_from_answers_and_new_questions_are_answered() -> None:
    rng, reasoner = Random(2), Reasoner()
    held = [ranked(rng) for _ in range(60)]
    for asked, _ in held:
        reasoner.read(asked)
    assert reasoner.learn([ranked(rng) for _ in range(30)]) == 30
    assert sum(reasoner.says(asked) == answer for asked, answer in held) >= 54


def test_a_place_whose_names_are_common_words_of_another_place_is_read_as_well_as_alone() -> None:
    """The things ranked are named by sixty words that the sentences of a second, larger place are made of.
    Read in one reasoner as two places, the ranked questions are answered as they are alone; read as one
    place, their names count as the words of a frame, their lines show no two things, and nothing is
    learned. One sentence of the larger place is worded like a line of the ranked: it is read there only
    where the two are one place, for among its own place's questions that frame is too rare."""
    rng = Random(8)
    names = sorted({name(rng) for _ in range(60)})
    held, taught = [ranked(rng, names) for _ in range(60)], [ranked(rng, names) for _ in range(30)]
    other: list[Question] = [(tuple(" ".join([name(rng), *rng.sample([*names, "outranks", "trails"], 6)]) for _ in range(3)), "which", ("yes", "no"))
                             for _ in range(520)]
    odd: Question = ((f"{name(rng)} outranks {name(rng)}",), "which", ("yes", "no"))
    scores, read = [], []
    for here, there in (("ranked", "other"), (None, None)):
        reasoner = Reasoner()
        for asked in [*other, odd]:
            reasoner.read(asked, there)
        for asked, _ in held:
            reasoner.read(asked, here)
        reasoner.learn(taught, here)
        scores.append(sum(reasoner.says(asked) == answer for asked, answer in held))
        read.append(len(reasoner.case(odd)[0]))
    assert scores[0] >= 54 and scores[1] <= 40
    assert read[0] == 0


def test_the_expert_answers_questions_given_as_text() -> None:
    rng = Random(3)
    shown = "\n\n".join(text(*ranked(rng)) for _ in range(30))
    asked = [ranked(rng) for _ in range(20)]
    said = WhatFollows().invoke(shown, tuple(text(one) for one, _ in asked))
    assert sum(given == answer for given, (_, answer) in zip(said, asked, strict=True)) >= 16
    assert question(text(*asked[0])) == asked[0]
    assert contribute(Store()) is not None


def ringed(rng: Random, kind: str) -> tuple[Question, str]:
    """Six lines between pairs of five things drawn at random, so that lines make rings, true of a hidden row
    (``rows``) or of a hidden mark on each thing (``marks``); the answers offered are worded like the lines."""
    things: list[str] = []
    while len(things) < 5:
        made = name(rng)
        if made not in things:
            things.append(made)
    world = WORLDS["ranks" if kind == "rows" else "marks"]
    if kind == "rows":
        hidden = dict(zip(things, rng.sample(range(5), 5), strict=True))
        frames = {"tops": ("under", True, True), "sits under": ("under", False, True)}
        true = {"tops": lambda a, b: hidden[a] > hidden[b], "sits under": lambda a, b: hidden[a] < hidden[b]}
    else:
        hidden = {thing: rng.randrange(2) for thing in things}
        frames = {"matches": ("same", False, True), "differs from": ("same", False, False)}
        true = {"matches": lambda a, b: hidden[a] == hidden[b], "differs from": lambda a, b: hidden[a] != hidden[b]}
    lines, told = [], []
    for _ in range(6):
        a, b = rng.sample(things[:4] if rng.random() < 0.8 else things, 2)
        frame = next(one for one in rng.sample(list(frames), 2) if true[one](a, b))
        lines.append(f"{a} {frame} {b}")
        told.append((a, world.meanings[frames[frame]], b))
    a, b = rng.sample(things, 2)
    allowed = world.allowed(told, (a, b)) or 0
    answer = next((frame for frame in frames if allowed & ~world.meanings[frames[frame]] == 0), "not told")
    first, second = list(frames)
    return (tuple(lines), f"which of {a} and {b}", (first, second, "not told")), answer


def test_the_worlds_found_have_the_written_marks_and_ranks_among_them() -> None:
    from nca_worlds.found import found, shape

    shapes = {shape(world) for world in found().values()}
    assert len(shapes) == 29 and shape(WORLDS["marks"]) in shapes and shape(WORLDS["ranks"]) in shapes
    assert len(found(known=(WORLDS["marks"], WORLDS["ranks"]))) == 27


def test_lines_that_make_rings_leave_the_world_they_were_written_of_before_any_answer() -> None:
    rng, reasoner = Random(4), Reasoner()
    for _ in range(40):
        reasoner.read(ringed(rng, "rows")[0])
    left = reasoner.left()["_ tops _"]
    assert left is not None and len(left) <= 8 and "ranks" in {name for name, _ in left}
    assert ("ranks", {"_ tops _": ("under", True, True), "_ sits under _": ("under", False, True)}) in left


def test_a_kind_of_question_never_answered_is_answered_from_its_lines_and_another_kind_taught_takes_nothing_away() -> None:
    """Before any answer a reading favours the one answer it sets apart from the others (core §82.22), which
    is enough here; what another kind of question then teaches must leave that standing."""
    rng, reasoner = Random(5), Reasoner()
    new = [ringed(rng, "marks") for _ in range(60)]
    for asked, _ in new:
        reasoner.read(asked)
    alone = sum(reasoner.says(asked) == answer for asked, answer in new)
    reasoner.learn([ringed(rng, "rows") for _ in range(20)])
    assert min(alone, sum(reasoner.says(asked) == answer for asked, answer in new)) >= 54


def test_lines_that_make_no_ring_are_not_sifted() -> None:
    rng, reasoner = Random(6), Reasoner()
    for _ in range(40):
        reasoner.read(ranked(rng)[0])
    assert reasoner.left()["_ outranks _"] is None


def chained(rng: Random, misread: bool = False) -> tuple[Question, str]:
    """Six things in a hidden order. Six lines, in two frames, say of each two neighbours and of one pair
    farther apart which is above; two things are asked about and the answer names the one above. A question
    ``misread`` has one name written for two things that are not neighbours."""
    things: list[str] = []
    while len(things) < 6:
        made = name(rng)
        if made not in things:
            things.append(made)
    far = rng.choice([(a, b) for a in range(6) for b in range(a + 2, 6)])
    if misread:
        things[far[1]] = things[far[0]]
    lines = [f"{things[a]} tops {things[b]}" if rng.random() < 0.5 else f"{things[b]} sits under {things[a]}"
             for a, b in [*zip(range(5), range(1, 6), strict=True), far] if things[a] != things[b]]
    rng.shuffle(lines)
    a, b = rng.sample(sorted({things.index(thing) for thing in things}), 2)
    return (tuple(lines), f"which of {things[a]} and {things[b]}", (things[a], things[b])), things[min(a, b)]


def test_answers_overrule_a_sifting_that_a_few_questions_read_wrongly_misled() -> None:
    """Three questions of sixty contradict the order they were written of, so the sifting drops it and leaves
    readings that say little; twenty answers bring back readings that answer rightly."""
    rng = Random(1)
    read = [chained(rng, misread=n < 3) for n in range(60)]
    taught = [chained(rng) for _ in range(20)]
    asked = [chained(rng) for _ in range(30)]
    scores = []
    for overrule in (True, False):
        reasoner = Reasoner(kept={})
        if not overrule:
            reasoner.stands = lambda frames: []  # type: ignore[method-assign]
        for one, _ in read + asked:
            reasoner.read(one)
        assert "v3r38" not in {world for world, _ in reasoner.left()["_ tops _"] or []}
        reasoner.learn(taught)
        scores.append(sum(reasoner.says(one) == answer for one, answer in asked))
    assert scores[0] >= 28 and scores[0] >= scores[1] + 4, scores
