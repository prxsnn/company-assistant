"""The benchmark questions, split once into a part for choosing and a part for reporting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FILE = Path("data/erag/data/questions/test.parquet")
SEED = 42


def load(ids: list[str]) -> pd.DataFrame:
    """Questions with the numbers of their documents. 40% of each type is for choosing."""
    table = pd.read_parquet(FILE)
    place: dict[str, list[int]] = {}
    for number, name in enumerate(ids):
        place.setdefault(name, []).append(number)
    # One question names the same document twice, and it must not count twice.
    table["gold"] = [
        [n for name in dict.fromkeys(names) for n in place[name]]
        for names in table["expected_doc_ids"]
    ]
    rng = np.random.default_rng(SEED)
    table["part"] = "test"
    for _, group in table.groupby("question_type"):
        picked = rng.permutation(group.index)[: round(0.4 * len(group))]
        table.loc[picked, "part"] = "dev"
    return table


def recall(found: list[int], gold: list[int]) -> float:
    return len(set(found) & set(gold)) / len(gold)
