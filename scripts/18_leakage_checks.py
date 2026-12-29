"""Do the test questions share documents or wording with the practice questions? Seconds, needs the index.

python scripts/18_leakage_checks.py
"""

import json
import sqlite3
from pathlib import Path

import numpy as np

from company_assistant import questions
from company_assistant.text import terms

ids = [
    i
    for (i,) in sqlite3.connect("index/documents.db").execute(
        "SELECT id FROM documents ORDER BY number"
    )
]
table = questions.load(ids)
dev, test = (table[(table["part"] == p) & (table["gold"].map(len) > 0)] for p in ("dev", "test"))
known = {number for gold in dev["gold"] for number in gold}
shared = test["gold"].map(lambda gold: bool(known & set(gold))).to_numpy()

words = [set(terms(q)) for q in table[table["part"] == "dev"]["question"]]
near = [
    max(len(a & b) / len(a | b) for b in words) for a in (set(terms(q)) for q in test["question"])
]

steps = json.loads(Path("results/search_test.json").read_text())["steps"]
out = {
    "practice questions with documents": len(dev), "test questions with documents": len(test),
    "test questions that share a document with practice": int(shared.sum()),
    "most words in common with a practice question": round(max(near), 3),
    "recall@10, all and without shared documents": {
        name: [round(float(each.mean()), 4), round(float(each[~shared].mean()), 4)]
        for name, each in ((n, np.array(s["each"])) for n, s in steps.items()) if len(each) == len(test)
    },
}  # fmt: skip
Path("results/leakage_checks.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
