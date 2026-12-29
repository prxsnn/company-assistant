"""BM25 keyword search over a posting list on disk.

The weights are computed once while building. A search only adds up a few slices of two arrays,
which stays fast for half a million documents and lets a permission filter act on every score.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .text import terms

NAMES = ("vocabulary", "starts", "documents", "weights")


K1, B = 1.2, 0.75  # the usual values


def build(
    doc: np.ndarray, term: np.ndarray, count: np.ndarray, length: np.ndarray
) -> dict[str, np.ndarray]:
    """Posting lists from (document, term, count) triples."""
    vocabulary, column = np.unique(term, return_inverse=True)
    order = np.argsort(column, kind="stable")
    column, doc, count = column[order], doc[order], count[order].astype(np.float32)
    frequency = np.bincount(column, minlength=len(vocabulary))
    starts = np.concatenate([[0], np.cumsum(frequency)]).astype(np.int64)
    rarity = np.log1p((len(length) - frequency + 0.5) / (frequency + 0.5)).astype(np.float32)
    slowdown = K1 * (1 - B + B * length / length.mean()).astype(np.float32)
    weight = rarity[column] * count * (K1 + 1) / (count + slowdown[doc])
    return {
        "vocabulary": vocabulary,
        "starts": starts,
        "documents": doc.astype(np.int32),
        "weights": weight.astype(np.float32),
    }


def rare(frequency: int, size: int) -> float:
    """How much a term says when it stands in so many of the documents. A term that is nowhere yet, such
    as the name of a new project, is the rarest of all."""
    return float(np.log1p((size - frequency + 0.5) / (frequency + 0.5)))


class View:
    """The index as one person sees it.

    How rare a word is, is counted only over the documents that this person may read. Counted over all of
    them, the order of the results would say a little about the hidden ones.
    """

    def __init__(self, index: Lexical, allowed: np.ndarray):
        self.index, self.allowed, self.size = index, allowed, int(allowed.sum())
        self.known: dict[int, float] = {}

    def rarity(self, term: int) -> float:
        if term not in self.known:
            documents = self.index.documents[self.index.part(term)]
            self.known[term] = rare(int(self.allowed[documents].sum()), self.size)
        return self.known[term]


class Lexical:
    def __init__(self, arrays: dict[str, np.ndarray], size: int, mean: float):
        self.vocabulary, self.starts = arrays["vocabulary"], arrays["starts"]
        self.documents, self.weights = arrays["documents"], arrays["weights"]
        self.size, self.mean = size, mean

    def part(self, term: int) -> slice:
        """The place of a term in the posting list. Empty for a term that is nowhere."""
        place = np.searchsorted(self.vocabulary, np.uint64(term))
        if place == len(self.vocabulary) or self.vocabulary[place] != np.uint64(term):
            return slice(0, 0)
        return slice(self.starts[place], self.starts[place + 1])

    def rarity(self, term: int) -> float:
        """How much a term says about a document, counted over all of them."""
        part = self.part(term)
        return rare(int(part.stop - part.start), self.size)

    def seen_by(self, allowed: np.ndarray) -> View:
        return View(self, allowed)

    def scores(self, query: str, view: View | None = None) -> np.ndarray:
        """BM25 score of every document, for everybody or as one person sees it."""
        total = np.zeros(self.size, dtype=np.float32)
        for term, repeat in terms(query).items():
            part = self.part(term)
            share = view.rarity(term) / self.rarity(term) if view else 1.0
            total[self.documents[part]] += repeat * share * self.weights[part]
        return total

    def text_scores(
        self, query: str, counted: list[Counter[int]], view: View | None = None
    ) -> np.ndarray:
        """The same score for documents that are not in the index yet, from their counted terms."""
        wanted = {t: n * (view or self).rarity(t) for t, n in terms(query).items()}
        out = np.zeros(len(counted), dtype=np.float32)
        for i, counts in enumerate(counted):
            slowdown = K1 * (1 - B + B * sum(counts.values()) / self.mean)
            for term in wanted.keys() & counts.keys():
                out[i] += wanted[term] * counts[term] * (K1 + 1) / (counts[term] + slowdown)
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            np.save(folder / f"{name}.npy", getattr(self, name))
        (folder / "info.json").write_text(json.dumps({"size": self.size, "mean": self.mean}))

    @classmethod
    def load(cls, folder: Path) -> Lexical:
        arrays = {n: np.load(folder / f"{n}.npy", mmap_mode="r") for n in NAMES}
        info = json.loads((folder / "info.json").read_text())
        return cls(arrays, info["size"], info["mean"])


def top(scores: np.ndarray, k: int, allowed: np.ndarray | None = None) -> np.ndarray:
    """The best k documents. `allowed` is applied before choosing, never after."""
    if allowed is not None:
        scores = np.where(allowed, scores, -np.inf)
    k = min(k, len(scores))
    best = np.argpartition(-scores, k - 1)[:k]
    best = best[np.argsort(-scores[best], kind="stable")]
    return best[scores[best] > 0]
