"""How many of the right documents reach the top, after each part of the search is added.

python scripts/02_search.py dev     # used for every choice
python scripts/02_search.py test    # run once, after the choices were made
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from company_assistant import questions
from company_assistant.library import FOUND, Library
from company_assistant.rerank import LARGE, ONCE, SMALL, Reranker, Size

FIRST = Size(  # the small model until decision 46
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "onnx/model_qint8_avx512_vnni.onnx",
    320,
    "[PAD]",
    look=ONCE,
)

# name: (search by meaning, extra words, second look)
STEPS = {
    "keywords": (False, False, None),
    "+ meaning": (True, False, None),
    "+ extra words": (True, True, None),
    "+ second look": (True, False, FIRST),
    "all, small model": (True, True, FIRST),
    "all, large model": (True, True, LARGE),
    "all, new small model": (True, True, SMALL),
}


class Everyone:
    """Stands in for the permissions, to compare with published results that have none."""

    def __init__(self, size: int):
        self.all = np.ones(size, dtype=bool)

    def allowed(self, person: str) -> np.ndarray:
        return self.all

    def may_read(self, person: str, number: int) -> bool:
        return True


def interval(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(42)
    means = values[rng.integers(0, len(values), (5000, len(values)))].mean(1)
    return np.percentile(means, [2.5, 97.5]).round(4).tolist()


def main(part: str) -> None:
    library = Library.load(Path("index"))
    ids = [i for (i,) in library.db.execute("SELECT id FROM documents ORDER BY number")]
    table = questions.load(ids)
    table = table[(table["part"] == part) & table["gold"].map(bool)]
    library.permissions = Everyone(library.lexical.size)
    extra = json.loads(Path("results/extra_terms.json").read_text())
    file = Path(f"results/search_{part}.json")
    out = json.loads(file.read_text())["steps"] if file.exists() else {}
    dense = library.dense
    for name, (meaning, more_words, size) in STEPS.items():
        if name in out:
            continue  # finished in an earlier run
        library.dense = dense if meaning else None
        library.reranker = Reranker(size) if size else None
        rows, times = [], []
        for q in table.itertuples():
            words = extra.get(q.question_id, []) if more_words else []
            begin = time.perf_counter()
            found = library.search("", q.question, FOUND, words)
            times.append(time.perf_counter() - begin)
            hits = [h.number for h in found.hits]
            rows.append([questions.recall(hits[:k], q.gold) for k in (5, 10, 50, 200)])
        rows = np.array(rows)
        by_type = {
            t: round(float(rows[(table["question_type"] == t).to_numpy(), 1].mean()), 4)
            for t in sorted(table["question_type"].unique())
        }
        out[name] = {
            **{
                f"recall@{k}": round(float(rows[:, i].mean()), 4)
                for i, k in enumerate((5, 10, 50, 200))
            },
            "recall@10 range": interval(rows[:, 1]),
            "recall@10 by type": by_type,
            "median seconds": round(float(np.median(times)), 3),
            "each": rows[:, 1].round(3).tolist(),
        }
        print(name, {k: v for k, v in out[name].items() if k != "each"}, flush=True)
        file.write_text(json.dumps({"questions": len(table), "steps": out}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
