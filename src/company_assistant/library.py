"""The documents, and one search over them for one person.

The large index is never changed. New and edited documents live in a small second part in memory
until the next rebuild, and removed ones are switched off. The database holds the truth, so a
restart brings both back.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .dense import Dense
from .lexical import Lexical, top
from .permissions import Permissions
from .rerank import Reranker, TorchReranker, best_passage
from .text import clean, terms

FOUND = 500  # documents that keyword search hands on
RERANKED = 50
MEANING, SECOND_LOOK, EXTRA = 0.2, 0.5, 0.2  # shares of the score, chosen on the dev questions


@dataclass(frozen=True)
class Hit:
    number: int
    id: str
    source: str
    title: str
    changed: str
    status: str
    score: float


@dataclass
class Found:
    hits: list[Hit]
    readable: int  # how many documents this person may read at all
    ms: dict[str, float] = field(default_factory=dict)


def spread(values: np.ndarray) -> np.ndarray:
    """Move the scores of one question to 0..1, so that different kinds can be added."""
    low, high = values.min(), values.max()
    return (values - low) / (high - low) if high > low else np.zeros_like(values)


class Library:
    def __init__(
        self,
        database: Path,
        lexical: Lexical,
        permissions: Permissions,
        dense: Dense | None = None,
        reranker: Reranker | TorchReranker | None = None,
    ):
        self.lexical, self.dense, self.reranker = lexical, dense, reranker
        self.permissions = permissions
        self.lock = threading.Lock()
        self.db = sqlite3.connect(database, check_same_thread=False)
        with self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS changes (number INTEGER PRIMARY KEY, id TEXT, "
                "source TEXT, title TEXT, text TEXT, changed TEXT, status TEXT, readers TEXT, "
                "removed INTEGER DEFAULT 0)"
            )
        self.alive = np.ones(lexical.size, dtype=bool)
        self.recent: list[Counter[int]] = []
        self.recent_text: list[str] = []
        self.revision = 0
        for row in self.db.execute("SELECT * FROM changes ORDER BY number").fetchall():
            self._apply(*row)

    # Reading

    def search(
        self,
        person: str,
        question: str,
        k: int = 10,
        extra_terms: Iterable[str] = (),
        second_look: bool = True,
    ) -> Found:
        clock, ms = time.perf_counter(), {}

        def lap(name: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            ms[name] = round((now - clock) * 1000, 1)
            clock = now

        with self.lock:
            allowed = self.permissions.allowed(person) & self.alive
            recent, recent_text = list(self.recent), list(self.recent_text)
        lap("permissions")
        words = self._keyword(question, recent)
        extra = " ".join(extra_terms)
        if extra:
            words += EXTRA * self._keyword(extra, recent)
        found = top(words, FOUND, allowed)
        lap("keywords")
        if not len(found):
            return Found([], int(allowed.sum()), ms)
        score = words[found] / words[found].max()
        if self.dense:
            near = self._meaning(question, found, recent_text)
            score = (1 - MEANING) * score + MEANING * spread(near)
            lap("meaning")
        order = np.argsort(-score, kind="stable")
        found, score = found[order], score[order]
        if self.reranker and second_look:
            head = min(RERANKED, len(found))
            rows = [self._row(int(n)) for n in found[:head]]
            texts = [f"{r[2][:200]}\n{best_passage(self.lexical, question, r[3])}" for r in rows]
            again = spread(self.reranker.scores(question, texts))
            mixed = (1 - SECOND_LOOK) * spread(score[:head]) + SECOND_LOOK * again
            order = np.argsort(-mixed, kind="stable")
            found, score = found[order], mixed[order]
            lap("second look")
        hits = [self.hit(int(n), float(s)) for n, s in zip(found[:k], score, strict=False)]
        return Found(hits, int(allowed.sum()), ms)

    def text(self, person: str, number: int) -> str | None:
        """The current text, or None. Asks about permission again, right before the text is used."""
        with self.lock:
            if not self.alive[number] or not self.permissions.may_read(person, number):
                return None
        return self._row(number)[3]

    def hit(self, number: int, score: float) -> Hit:
        id_, source, title, _, changed, status = self._row(number)
        return Hit(number, id_, source, title, changed, status, round(score, 4))

    def _keyword(self, query: str, recent: list[Counter[int]]) -> np.ndarray:
        scores = self.lexical.scores(query)
        if not recent:
            return scores
        return np.concatenate([scores, self.lexical.text_scores(query, recent)])

    def _meaning(self, question: str, found: np.ndarray, recent: list[str]) -> np.ndarray:
        out = np.zeros(len(found), dtype=np.float32)
        old = found < self.lexical.size
        if old.any():
            out[old] = self.dense.scores(question, found[old])
        if not old.all():
            texts = [recent[n - self.lexical.size] for n in found[~old]]
            out[~old] = self.dense.text_scores(question, texts)
        return out

    def _row(self, number: int) -> tuple[str, str, str, str, str, str]:
        table = "documents" if number < self.lexical.size else "changes"
        query = f"SELECT id, source, title, text, changed, status FROM {table} WHERE number = ?"
        with self.lock:
            return self.db.execute(query, (number,)).fetchone()

    # Writing

    def numbers(self, id_: str) -> list[int]:
        """All live copies of a document."""
        with self.lock:
            rows = self.db.execute("SELECT number FROM documents WHERE id = ?", (id_,)).fetchall()
            rows += self.db.execute("SELECT number FROM changes WHERE id = ?", (id_,)).fetchall()
            return [n for (n,) in rows if self.alive[n]]

    def put(
        self, id_: str, source: str, title: str, text: str, changed: str, readers: list[str]
    ) -> int:
        """Add a document, or replace every older copy of it. It can be found at once."""
        old = self.numbers(id_)
        with self.lock, self.db:
            for number in old:
                self._store_removal(number)
            number = len(self.alive)
            row = (number, id_, source, title, clean(source, text), changed, "")
            row += (json.dumps(sorted(readers)), 0)
            self.db.execute("INSERT INTO changes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", row)
            self._apply(*row)
        return number

    def remove(self, id_: str) -> int:
        """Switch off every copy. The text of the copy itself is erased from the database."""
        old = self.numbers(id_)
        with self.lock, self.db:
            for number in old:
                self._store_removal(number)
        return len(old)

    def share(self, id_: str, readers: list[str]) -> int:
        """Replace the readers of a document."""
        numbers = self.numbers(id_)
        with self.lock, self.db:
            for number in numbers:
                new = json.dumps(sorted(readers))
                self.db.execute(
                    "INSERT INTO changes (number, readers) VALUES (?, ?) "
                    "ON CONFLICT (number) DO UPDATE SET readers = excluded.readers",
                    (number, new),
                )
                self.permissions.set(number, readers)
            self.revision += 1
        return len(numbers)

    def _store_removal(self, number: int) -> None:
        self.db.execute(
            "INSERT INTO changes (number, removed) VALUES (?, 1) "
            "ON CONFLICT (number) DO UPDATE SET removed = 1, text = '', title = ''",
            (number,),
        )
        if number < self.lexical.size:
            self.db.execute(
                "UPDATE documents SET text = '', title = '' WHERE number = ?", (number,)
            )
        self.alive[number] = False
        self.revision += 1

    def _apply(self, number, id_, source, title, text, changed, status, readers, removed) -> None:
        """Bring one stored change into memory. Changes come in the order of their numbers."""
        if number >= self.lexical.size:
            self.alive = np.append(self.alive, True)
            self.recent.append(terms(f"{title}\n{text}"))
            self.recent_text.append(f"{title}\n{text}")
        if readers is not None:
            self.permissions.set(number, json.loads(readers))
        if removed:
            self.alive[number] = False
        self.revision += 1

    @classmethod
    def load(cls, folder: Path, reranker: Reranker | TorchReranker | None = None) -> Library:
        return cls(
            folder / "documents.db",
            Lexical.load(folder / "bm25"),
            Permissions.load(folder / "permissions"),
            Dense.load(folder / "dense"),
            reranker,
        )
