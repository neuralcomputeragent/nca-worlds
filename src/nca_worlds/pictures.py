"""A page read into sentences: its marks grouped into rows, each mark named by its look.

The paper is the commonest colour and anything darker or more coloured is ink. Ink that touches is one piece;
pieces close together on a row are one mark (the letters of a word), and a large piece that is mostly empty
inside with its ink along the rim of its box is a border and is left out. A mark's name is made from its ink as drawn and its hue or lack of one, so the same
mark has the same name wherever and whenever it is drawn; two marks on one page of one hue whose shapes, laid
on a small grid, differ in little share a name. Marks that overlap in height make a row, read from the left; where
a row leaves the paper wide between two marks, a new sentence begins there (``parted``). Nothing
here knows what any mark is: which names are things and which are words of a frame is for the reader to find,
as with text.
"""
from __future__ import annotations

import zlib
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

Box = tuple[int, int, int, int]
Mark = tuple[Box, int, list[tuple[np.ndarray, int]], list[Box]]
Seen = tuple[str, Box, int]


def pieces(ink: np.ndarray) -> list[tuple[Box, int, float]]:
    """The pieces of ink that touch, corners counting: each its box (top, left, bottom, right), how much ink
    is its own, and how much of that lies in the outer tenth of the box."""
    seen = np.zeros_like(ink, dtype=bool)
    out = []
    for y, x in zip(*np.nonzero(ink), strict=True):
        if seen[y, x]:
            continue
        stack, own = [(int(y), int(x))], []
        seen[y, x] = True
        while stack:
            a, b = stack.pop()
            own.append((a, b))
            for c in range(max(a - 1, 0), min(a + 2, ink.shape[0])):
                for d in range(max(b - 1, 0), min(b + 2, ink.shape[1])):
                    if ink[c, d] and not seen[c, d]:
                        seen[c, d] = True
                        stack.append((c, d))
        at = np.array(own)
        top, left, bottom, right = at[:, 0].min(), at[:, 1].min(), at[:, 0].max() + 1, at[:, 1].max() + 1
        high, wide = max((bottom - top) / 10, 1), max((right - left) / 10, 1)
        rim = ((at[:, 0] < top + high) | (at[:, 0] >= bottom - high) | (at[:, 1] < left + wide) | (at[:, 1] >= right - wide)).mean()
        out.append(((int(top), int(left), int(bottom), int(right)), len(own), float(rim)))
    return out


def shape(mask: np.ndarray, grid: int = 6) -> np.ndarray:
    """How much of each square of a grid laid over a piece is inked, against the piece on the whole."""
    high, wide = mask.shape
    out = np.kron(mask.astype(float), np.ones((grid, grid))).reshape(grid, high, grid, wide).mean(axis=(1, 3))
    return out / max(out.mean(), 1e-9)


def hue(page: np.ndarray, ink: np.ndarray, box: Box) -> int:
    """A mark's hue in twelfths of the round, or 12 where it has little colour."""
    top, left, bottom, right = box
    colour = page[top:bottom, left:right, :3][ink[top:bottom, left:right]].astype(float)
    vivid = colour[colour.max(axis=1) - colour.min(axis=1) > 60]
    if len(vivid) < 0.25 * len(colour):
        return 12
    r, g, b = vivid.mean(axis=0)
    return int(np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360 // 30)


def name(code: int) -> str:
    """Letters for a number, so that a mark's name reads as a word."""
    out = ""
    for _ in range(7):
        code, digit = divmod(code, 26)
        out += "abcdefghijklmnopqrstuvwxyz"[digit]
    return out


def marks(page: np.ndarray, near: float = 0.41) -> list[list[Mark]]:
    """The rows of a page (height by width by at least three colours), top to bottom, each its marks from the
    left: a mark is its box, its hue, the shape and exact ink of each of its pieces from the left, and their boxes. Pieces
    nearer than ``near`` of the height of the row's middle piece are one mark."""
    flat = page[:, :, :3].reshape(-1, 3)
    paper = np.array(Counter(map(tuple, flat[:: max(1, len(flat) // 5000)])).most_common(1)[0][0], dtype=int)
    colour = page[:, :, :3].astype(int)
    ink = (np.abs(colour - paper).sum(axis=2) > 120) | (colour.max(axis=2) - colour.min(axis=2) > 60)
    boxes = [box for box, own, rim in pieces(ink) if own > 0.2 * (box[2] - box[0]) * (box[3] - box[1]) or rim < 0.8 or (box[2] - box[0]) * (box[3] - box[1]) < 400]
    boxes.sort(key=lambda box: ((box[0] + box[2]) / 2, box[1]))
    lines: list[list[Box]] = []
    for box in boxes:
        for line in lines:
            top, bottom = min(one[0] for one in line), max(one[2] for one in line)
            if min(bottom, box[2]) - max(top, box[0]) > 0.5 * min(bottom - top, box[2] - box[0]):
                line.append(box)
                break
        else:
            lines.append([box])
    out = []
    for line in sorted(lines, key=lambda line: min(one[0] for one in line)):
        line.sort(key=lambda box: box[1])
        tall = float(np.median([one[2] - one[0] for one in line]))
        groups = [[line[0]]]
        for box in line[1:]:
            if box[1] - max(one[3] for one in groups[-1]) < near * tall:
                groups[-1].append(box)
            else:
                groups.append([box])
        row = []
        for group in groups:
            whole = (min(one[0] for one in group), group[0][1], max(one[2] for one in group), max(one[3] for one in group))
            looks = [(shape(ink[a:c, b:d]), zlib.crc32(np.packbits(ink[a:c, b:d]).tobytes() + repr((c - a, d - b)).encode()))
                     for a, b, c, d in group]
            row.append((whole, hue(page, ink, whole), looks, group))
        out.append(row)
    return out


def apart(first: Mark, second: Mark) -> float | None:
    """How unlike two marks are: 0 where their ink is the same piece for piece; else the average, over their
    pieces in order and the squares of the grid, of how far the shapes differ; ``None`` where they differ in
    hue, in how many pieces they have, or in proportion by more than a third."""
    (a, b, c, d), tint, mine = first[:3]
    (e, f, g, h), other, yours = second[:3]
    if tint != other or len(mine) != len(yours) or not 0.75 < ((d - b) / (c - a)) / ((h - f) / (g - e)) < 1.33:
        return None
    if all(one[1] == two[1] for one, two in zip(mine, yours, strict=True)):
        return 0.0
    return float(np.mean([np.abs(one[0] - two[0]).mean() for one, two in zip(mine, yours, strict=True)]))


def begins(boxes: Sequence[Box], wide: float = 8.0) -> list[bool]:
    """For each mark of a row, by its box, whether a sentence begins with it: the first does, and one farther
    from the mark before it than ``wide`` times the height of the row's middle mark."""
    tall = sorted(bottom - top for top, _, bottom, _ in boxes)[len(boxes) // 2] if boxes else 0
    return [at == 0 or box[1] - boxes[at - 1][3] > wide * tall for at, box in enumerate(boxes)]


def seen(page: np.ndarray, near: float = 0.41, alike: float = 0.4, wide: float = 8.0) -> list[list[Seen]]:
    """The rows of a page, top to bottom, each its marks from the left: a mark's name, its box and how much
    ink it has. Two marks of one page less than ``alike`` apart (``apart``) share a name, save two of one
    sentence of a row (``begins``) whose ink is not the very same. A mark like none before it that is, but for
    its last piece, the very ink of one is read as that one and the piece after it."""
    out = []
    known: list[tuple[Mark, str, tuple[int, int]]] = []
    place = (0, 0)
    flat = page[:, :, :3].reshape(-1, 3)
    paper = np.array(Counter(map(tuple, flat[:: max(1, len(flat) // 5000)])).most_common(1)[0][0], dtype=int)
    colour = page[:, :, :3].astype(int)
    ink = (np.abs(colour - paper).sum(axis=2) > 120) | (colour.max(axis=2) - colour.min(axis=2) > 60)

    def like(mark: Mark, most: float = alike) -> str | None:
        close = [(far, given) for far, given in ((apart(other, mark), given) for other, given, _ in known) if far is not None and far < most]
        if not close:
            return None
        far, found = min(close)
        return None if far > 0 and any(found == given and at == place for _, given, at in known) else found

    def named(mark: Mark) -> Seen:
        found = like(mark)
        if found is None:
            found = name(zlib.crc32(repr([exact for _, exact in mark[2]]).encode()) * 13 + mark[1])
        known.append((mark, found, place))
        return found, mark[0], sum(int(ink[a:c, b:d].sum()) for a, b, c, d in mark[3])

    for row in marks(page, near):
        said = []
        for mark, first in zip(row, begins([one[0] for one in row], wide), strict=True):
            place = (len(out), place[1] + first)
            (top, left, bottom, _), tint, looks = mark[:3]
            if like(mark) is None and len(looks) > 1:
                (_, _, _, cut), end = mark[3][-2], mark[3][-1]
                head: Mark = ((top, left, bottom, cut), tint, looks[:-1], mark[3][:-1])
                if like(head, 1e-9) is not None:
                    said += [named(head), named((end, tint, looks[-1:], [end]))]
                    continue
            said.append(named(mark))
        out.append(said)
    return out


def rows(page: np.ndarray, near: float = 0.41, alike: float = 0.4) -> list[list[str]]:
    """The rows of a page, top to bottom, each the names of its marks from the left (``seen``)."""
    return [[given for given, _, _ in row] for row in seen(page, near, alike)]


def compared(page: Sequence[Sequence[Seen]], thing: Callable[[str], bool], margin: float = 0.1) -> list[tuple[str, str, str]]:
    """The things of a page set against each other: for every two of them and each of three respects, width,
    height and ink, a sentence of the one, the respect's word, the other, where the one has more by over
    ``margin`` of the other's. Things come from the left."""
    things: dict[str, tuple[int, int, int, int]] = {}
    for row in page:
        for given, (top, left, bottom, right), ink in row:
            if thing(given) and given not in things:
                things[given] = (left, right - left, bottom - top, ink)
    order = sorted(things, key=lambda given: things[given][0])
    return [(one, word, other) for one in order for other in order if one != other
            for at, word in ((1, "wider"), (2, "taller"), (3, "fuller")) if things[one][at] > (1 + margin) * things[other][at]]


def parted(row: Sequence[Seen], wide: float = 8.0) -> list[list[Seen]]:
    """A row as the sentences set side by side on it (``begins``)."""
    out: list[list[Seen]] = []
    for mark, first in zip(row, begins([box for _, box, _ in row], wide), strict=True):
        if first:
            out.append([mark])
        else:
            out[-1].append(mark)
    return out


def question(page: Sequence[Sequence[Seen]], thing: Callable[[str], bool], mark: str = "", margin: float = 0.1,
             wide: float = 8.0) -> tuple[tuple[str, ...], str, tuple[str, ...]] | None:
    """A page as a question, its sentences the rows parted where the paper is left wide (``parted``). Where
    two sentences or more show two things each, they are the question's, the
    one whose frame is said least on the page, the last of those, asks, and the answers offered are its two
    things in order. Otherwise the sentences are the page's things compared (``compared``), and the things,
    from the left, are asked about and offered. ``mark`` is added to the name of every thing, so that a
    thing of one page is no thing of another. ``None`` where the page shows fewer than two things."""
    words = [[given for given, _, _ in part] for row in page for part in parted(row, wide)]
    two = [(tuple(word + mark for word in row if thing(word)), " ".join("_" if thing(word) else word for word in row),
            " ".join(word + mark if thing(word) else word for word in row)) for row in words]
    two = [row for row in two if len(row[0]) == 2]
    if len(two) >= 2:
        count = Counter(frame for _, frame, _ in two)
        asks = min(reversed(two), key=lambda row: count[row[1]])
        return tuple(said for _, _, said in two if said != asks[2]), asks[2], asks[0]
    lines = compared(page, thing, margin)
    things = list(dict.fromkeys(one + mark for one, _, _ in lines))
    things = sorted({*things, *(other + mark for _, _, other in lines)}, key=lambda given: next(
        box[1] for row in page for one, box, _ in row if one + mark == given))
    if len(things) < 2:
        return None
    return tuple(f"{one}{mark} {word} {other}{mark}" for one, word, other in lines), " ".join(things), tuple(things)
