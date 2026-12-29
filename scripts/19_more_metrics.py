"""Other metrics for the same saved results. Added afterwards: the main metrics were fixed before.

    python scripts/19_more_metrics.py gpt-oss-20b-colab gemma4-judge

Would another metric tell another story? Search: the order of the results (MRR, nDCG) and how clean the list
is (precision). Answers: when does the assistant decline, and when should it have? Asks no model, takes seconds.
"""

import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

look = import_module("17_second_look")
report = import_module("15_answer_report")


def order_metrics(found: list[int], gold: list[int]) -> dict[str, float]:
    hit = np.array([n in gold for n in found[:10]], float)
    worth = 1 / np.log2(np.arange(2, 12))[: len(hit)]
    first = np.flatnonzero(np.isin(found, gold))
    return {
        "recall@8": hit[:8].sum() / len(gold), "recall@10": hit.sum() / len(gold),
        "precision@8": hit[:8].mean(), "best possible precision@8": min(len(gold), 8) / 8,
        "MRR": 1 / (first[0] + 1) if len(first) else 0.0,
        "nDCG@10": (hit * worth).sum() / worth[: min(len(gold), 10)].sum(),
        "first result is right": hit[0], "every document in the 8": float(hit[:8].sum() == len(gold)),
    }  # fmt: skip


def search() -> dict:
    rows, scores = look.table("test")
    choice = json.loads(look.CHOICE.read_text())
    ways = {"50 documents": choice["in use"][:4], "200 documents": choice["chosen"][:4]}
    table = {}
    for way, (name, *setting) in ways.items():
        each = []
        for r in rows:
            order, _ = look.ranked(r, scores[name][r["question_id"]], *setting)
            each.append(order_metrics([r["numbers"][j] for j in order], r["gold"]))
        table[way] = {k: np.array([e[k] for e in each]) for k in each[0]}
    old, new = table.values()
    draws = np.random.default_rng(42).integers(0, len(rows), (5000, len(rows)))
    return {"questions": len(rows)} | {
        k: {
            "50 documents": round(float(old[k].mean()), 3), "200 documents": round(float(new[k].mean()), 3),
            "range of the gain": np.percentile((new[k] - old[k])[draws].mean(1), [2.5, 97.5]).round(3).tolist(),
        }
        for k in old
    }  # fmt: skip


def declining(model: str, judge: str) -> dict:
    """Declining is right when the person can't have the answer: no document has it, or none they may open."""
    grades, nobody = report.read_grades(judge), report.unreadable()
    cells = {}
    for run, inside in (("after", True), ("after_outsiders", False)):
        path = Path(f"results/answers_new_{model}_{run}.jsonl")
        for a in map(json.loads, path.open()):
            if "failed" in a:
                continue
            i = a["question_id"]
            known = inside and a["type"] != report.NOTHING and i not in nobody
            right = grades.get(f"{path.stem}:{i}", {}).get("aligned") == "yes"
            what = "declined" if a["declined"] else "right" if right else "wrong"
            key = ("could be answered" if known else "could not be answered", what)
            cells[key] = cells.get(key, 0) + 1
    yes, no = (
        {w: cells.get((k, w), 0) for w in ("declined", "right", "wrong")}
        for k in ("could be answered", "could not be answered")
    )
    precision = no["declined"] / (no["declined"] + yes["declined"])
    recall = no["declined"] / sum(no.values())
    return {
        "could be answered": yes, "could not be answered": no,
        "precision of declining": round(precision, 3), "recall of declining": round(recall, 3),
        "F1 of declining": round(2 * precision * recall / (precision + recall), 3),
        "answers that could be right but were declined": round(yes["declined"] / sum(yes.values()), 3),
    }  # fmt: skip


if __name__ == "__main__":
    out = {"search, 282 test questions": search(), "declining": declining(*sys.argv[1:3])}
    Path("results/more_metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
