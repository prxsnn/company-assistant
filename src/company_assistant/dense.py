"""Search by meaning: one small vector for each passage of a document.

Only the documents that keyword search already found are compared. On the benchmark this finds as
much as comparing all 2.6 million passages, and it takes milliseconds instead of half a second.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

NAME, DIMENSIONS = "minishlab/potion-retrieval-32M", 256
PASSAGE, STEP = 1200, 1000
SCALE = 254  # vectors are stored as whole numbers from -127 to 127


class Dense:
    def __init__(self, vectors: np.ndarray, starts: np.ndarray, model):
        """`starts[d]` is the first passage of document d."""
        self.vectors, self.model = vectors, model
        self.starts = np.append(starts, len(vectors))

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(texts).astype(np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def scores(self, query: str, documents: np.ndarray) -> np.ndarray:
        """The best passage score of each of these documents."""
        first, last = self.starts[documents], self.starts[documents + 1]
        rows = np.concatenate([np.arange(a, b) for a, b in zip(first, last, strict=True)])
        near = self.vectors[rows].astype(np.float32) @ self.encode([query])[0]
        begin = np.concatenate([[0], np.cumsum(last - first)[:-1]])
        return np.maximum.reduceat(near, begin) / SCALE

    def nearest(self, query: str, documents: np.ndarray) -> list[int]:
        """Where in each of these documents the passage nearest in meaning begins."""
        asked = self.encode([query])[0]
        parts = (self.vectors[self.starts[d] : self.starts[d + 1]] for d in documents)
        return [int(np.argmax(v.astype(np.float32) @ asked)) * STEP for v in parts]

    def nearest_in(self, query: str, text: str) -> int:
        """The same for a text that is not in the index yet."""
        return int(np.argmax(self.encode(passages(text)) @ self.encode([query])[0])) * STEP

    def text_scores(self, query: str, texts: list[str]) -> np.ndarray:
        """The same for documents that are not in the index yet."""
        q = self.encode([query])[0]
        return np.array([float((self.encode(passages(t)) @ q).max()) for t in texts])

    @classmethod
    def load(cls, folder: Path) -> Dense:
        from model2vec import StaticModel

        model = StaticModel.from_pretrained(NAME, dimensionality=DIMENSIONS)
        vectors = np.load(folder / "vectors.npy", mmap_mode="r")
        return cls(vectors, np.load(folder / "starts.npy"), model)


def passages(text: str) -> list[str]:
    """Overlapping stretches, so that a sentence on an edge is whole in one of them."""
    return [text[i : i + PASSAGE] for i in range(0, max(len(text) - PASSAGE + STEP, 1), STEP)]


def pack(vectors: np.ndarray) -> np.ndarray:
    """One byte per number. The largest values are cut off, which costs next to nothing."""
    vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
    return np.round(vectors * SCALE).clip(-127, 127).astype(np.int8)
