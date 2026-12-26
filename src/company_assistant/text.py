"""Clean the raw documents and cut text into search terms."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from hashlib import blake2b

import Stemmer

_STEM = Stemmer.Stemmer("english")
# Words and numbers, and also whole names such as dp-132-usw, max_file_size or v1.2.
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_PART = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in into "
    "is it its me my of on or our should so than that the their them then there these they this to "
    "us was we were what when where which who why will with would you your".split()
)


def clean(source: str, content: str) -> str:
    """Chats, emails and transcripts arrive with line breaks written out as backslash and n.

    Left alone, they glue an n to the next word, so "nHi" would be indexed instead of "Hi".
    """
    text = content.replace("\\n", "\n").replace("\\t", " ").replace('\\"', '"').replace("\\'", "'")
    if source == "gmail" and text.startswith("["):
        text = re.sub(r"""['"],\s*['"](?=From: )""", "\n\n---\n\n", text.strip("[]'\""))
    return text.replace("||", "\n")


@lru_cache(maxsize=500_000)
def _forms(token: str) -> tuple[int, ...]:
    """Ids of a token: its stem, and for a compound name also its parts."""
    parts = _PART.findall(token)
    words = parts if len(parts) == 1 else [*parts, token]
    kept = [w if any(c.isdigit() for c in w) else _STEM.stemWord(w) for w in words]
    return tuple(term_id(w) for w in kept if w not in STOP)


def term_id(word: str) -> int:
    """The same 64-bit number for a word in every process and on every machine."""
    return int.from_bytes(blake2b(word.encode(), digest_size=8).digest(), "little")


def terms(text: str) -> Counter[int]:
    counts: Counter[int] = Counter()
    for token, n in Counter(_TOKEN.findall(text.lower())).items():
        for term in _forms(token):
            counts[term] += n
    return counts
