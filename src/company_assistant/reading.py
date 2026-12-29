"""Choose what the model reads.

A free language model reads only a few pages at a time. So the found documents are cut into pieces, and
the room goes to the pieces that hold the most of the question, whichever document they are in. A long
and promising document gets more room than a short or doubtful one.
"""

from __future__ import annotations

import re

from .lexical import Lexical, View
from .text import terms

PIECE = 800  # characters. 400 to 1,200 worked equally well
DOCUMENT = 0.5  # how much the place of the document counts, against the words in the piece
GAP = "\n[...]\n"  # where the model does not see the whole text


def pieces(text: str, size: int = PIECE) -> list[str]:
    """Cut a text at line ends, and a line that is too long between two words."""
    out, piece = [], ""
    for line in re.split(r"(?<=\n)", text):
        while len(line) > size:
            space = line.rfind(" ", size // 2, size)
            cut = space if space > 0 else size
            out, piece = [*out, piece], ""
            out, line = [*out, line[:cut]], line[cut:]
        if len(piece) + len(line) > size:
            out, piece = [*out, piece], ""
        piece += line
    return [p for p in [*out, piece] if p.strip()]


def share_room(
    index: Lexical | View,
    question: str,
    documents: list[tuple[float, str]],
    room: int,
    size: int = PIECE,
    document: float = DOCUMENT,
) -> list[str]:
    """What the model gets to read of each document, together at most `room` characters.

    `documents` are the scores and texts of a search, best first. A document of which nothing is worth
    reading gets an empty string.
    """
    wanted = {t: index.rarity(t) for t in terms(question)}
    whole = sum(wanted.values()) or 1.0
    best = max((score for score, _ in documents), default=0.0) or 1.0
    cut = [pieces(text, size) for _, text in documents]
    value = {}
    for d, (score, _) in enumerate(documents):
        for p, piece in enumerate(cut[d]):
            held = sum(wanted[t] for t in terms(piece).keys() & wanted.keys()) / whole
            value[d, p] = (1 - document) * held + document * score / best
    chosen: list[list[int]] = [[] for _ in documents]
    for d, p in sorted(value, key=lambda place: -value[place]):
        if len(cut[d][p]) <= room:
            room -= len(cut[d][p])
            chosen[d].append(p)
    out = []
    for d, kept in enumerate(chosen):
        text, last = "", -1
        for p in sorted(kept):
            text += (GAP if p > last + 1 else "") + cut[d][p]
            last = p
        out.append(text + (GAP if kept and last < len(cut[d]) - 1 else ""))
    return out
