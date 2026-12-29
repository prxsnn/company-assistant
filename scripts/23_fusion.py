"""Add the scores of the two searches, or their ranks? Compared on the practice questions.

python scripts/23_fusion.py

Scores: both are moved to 0 to 1 and added with a weight. Ranks: Reciprocal Rank Fusion adds
1 / (60 + place), so the scales do not matter, but neither does how far ahead the first one is.
"""

import json
from importlib import import_module
from pathlib import Path

import numpy as np

from company_assistant.lexical import top
from company_assistant.library import FOUND, spread

LOOK = (5, 8, 10, 50)


def by_rank(first: np.ndarray, second: np.ndarray, share: float, k: int = 60) -> np.ndarray:
    def place(scores: np.ndarray) -> np.ndarray:
        out = np.empty(len(scores))
        out[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
        return out

    return (1 - share) / (k + place(first)) + share / (k + place(second))


def main() -> None:
    reading = import_module("10_reading")
    b = reading.Benchmark()
    library, people = b.library, json.loads(reading.PEOPLE.read_text())
    each: dict[str, list[list[float]]] = {}
    for i in b.part("dev"):
        person, q = people[i]["with_access"], b.table.loc[i]
        if not person:
            continue
        allowed = library.permissions.allowed(person) & library.alive
        gold = {int(n) for n in q.gold if allowed[int(n)]}
        if not gold:
            continue  # nobody could find these
        words = library._keyword(q.question, [], library.lexical.seen_by(allowed))
        found = top(words, FOUND, allowed)
        words, near = words[found], library._meaning(q.question, found, [])
        ways = {
            "keywords alone": words,
            "scores, 80 to 20": 0.8 * words / words.max() + 0.2 * spread(near),
            "scores, half and half": 0.5 * words / words.max() + 0.5 * spread(near),
            "ranks, 80 to 20": by_rank(words, near, 0.2),
            "ranks, half and half": by_rank(words, near, 0.5),
        }
        for name, scores in ways.items():
            first = found[np.argsort(-scores, kind="stable")].tolist()
            hits = [len(set(first[:k]) & gold) / len(gold) for k in LOOK]
            each.setdefault(name, []).append(hits)
    out = {"practice questions": len(each["keywords alone"]), "right documents in the top": LOOK}
    out |= {name: np.mean(v, 0).round(4).tolist() for name, v in each.items()}
    Path("results/fusion.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
