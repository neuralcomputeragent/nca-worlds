"""Meanings sifted by whole readings: one reading of every frame together that explains the most answers."""
from __future__ import annotations

from collections.abc import Hashable
from math import sqrt

Key = tuple[Hashable, str]
Fit = tuple[str, bool]
FITS: tuple[Fit, ...] = (("must", True), ("must", False), ("could", True), ("could", False))


def band(least: int, met: int) -> float:
    """Two standard errors of a count of ``least`` in ``met``."""
    return 2 * sqrt(least * (1 - least / max(met, 1)))


def whole(frames: dict[Key, set[Hashable]], asks: dict[str, set[Fit]],
          tables: list[tuple[list[Key], list[set[Hashable]], str, list[tuple[tuple[Hashable, ...], frozenset[Fit]]]]]) -> None:
    """Keep, of what is left, the meanings that some one reading of every frame together holds while it
    explains the most answered questions, within two standard errors. A meaning may be in a reading
    that explains each question it meets and yet in no one reading that explains them all. The reading
    explaining most is sought from every reading that explains the first questions, each frame in turn
    given the meaning under which most are explained until none gains; then each other meaning of each
    frame is tried in its place, the rest sought again."""
    looked = [({given: fits for given, fits in found}, keys, asked) for keys, _, asked, found in tables if found]
    if not looked:
        return
    slots: dict[Hashable, list[Hashable]] = {**{key: sorted(kept, key=repr) for key, kept in frames.items()},
                                             **{("asks", asked): sorted(kept) for asked, kept in asks.items()}}

    def explained(reading: dict[Hashable, Hashable]) -> int:
        return sum(reading["asks", asked] in found.get(tuple(reading[key] for key in keys), ()) for found, keys, asked in looked)

    def climbed(reading: dict[Hashable, Hashable], fixed: Hashable = None) -> tuple[int, dict[Hashable, Hashable]]:
        best = explained(reading)
        while True:
            gained = False
            for slot, choices in slots.items():
                if slot == fixed:
                    continue
                for choice in choices:
                    if choice != reading[slot]:
                        tried = explained({**reading, slot: choice})
                        if tried > best:
                            reading, best, gained = {**reading, slot: choice}, tried, True
            if not gained:
                return best, reading

    plain = {slot: choices[0] for slot, choices in slots.items()}
    starts = []
    for found, keys, asked in looked[:4]:
        for given, fits in list(found.items())[:60]:
            if all(meaning in slots[key] for key, meaning in zip(keys, given, strict=True)) and fits & set(slots["asks", asked]):
                starts.append({**plain, **dict(zip(keys, given, strict=True)), ("asks", asked): min(fits & set(slots["asks", asked]))})
    best, reading = max((climbed(start) for start in starts or [plain]), key=lambda one: one[0])
    least = len(looked) - best
    bar = least + band(least, len(looked))
    for slot, choices in slots.items():
        kept = {choice for choice in choices
                if choice == reading[slot] or len(looked) - climbed({**reading, slot: choice}, slot)[0] <= bar}
        if slot in frames:
            frames[slot] = kept
        else:
            asks[slot[1]] = kept  # type: ignore[index,assignment]
