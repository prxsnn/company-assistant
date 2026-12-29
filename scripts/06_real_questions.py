"""The same search, with the same settings, on real questions from customers of a real company.

WixQA: 6,221 help articles of Wix, and two sets of 200 questions. The first set was written by real
customers. The second was made short from real chats with support.
"""

import ast
import json
import shutil
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from company_assistant.build import write_index
from company_assistant.dense import Dense
from company_assistant.lexical import Lexical
from company_assistant.library import Library
from company_assistant.permissions import COMPANY, Permissions
from company_assistant.questions import recall
from company_assistant.rerank import LARGE, SMALL, Reranker

FIRST = import_module("02_search").FIRST

DATA, INDEX = Path("data/wixqa"), Path("index-wix")
OUT = Path("results/real_questions.json")
SETS = {"written by customers": "wixqa_expertwritten", "shortened chats": "wixqa_simulated"}


def main(with_large: bool) -> None:
    articles = pd.read_json(DATA / "wix_kb_corpus/wix_kb_corpus.jsonl", lines=True)
    place = {i: n for n, i in enumerate(articles["id"])}
    shutil.rmtree(INDEX, ignore_errors=True)
    rows = [(n, a.id, "help", a.title, a.contents) for n, a in enumerate(articles.itertuples())]
    write_index(INDEX, iter([rows[i : i + 1000] for i in range(0, len(rows), 1000)]), 4)
    reader = {"name": "Reader", "title": "", "groups": []}
    everyone = Permissions([[COMPANY]], np.zeros(len(rows), dtype=np.int32), {"reader": reader})
    library = Library(INDEX / "documents.db", Lexical.load(INDEX / "bm25"), everyone)
    dense = Dense.load(INDEX / "dense")
    steps = {"keywords": (None, None), "+ meaning": (dense, None), "+ small model": (dense, FIRST)}
    steps["+ new small model"] = (dense, SMALL)
    if with_large:
        steps["+ large model"] = (dense, LARGE)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for label, folder in SETS.items():
        table = pd.read_json(DATA / folder / "test.jsonl", lines=True)
        gold = [[place[i] for i in ast.literal_eval(str(ids))] for ids in table["article_ids"]]
        out.setdefault(label, {"questions": len(table)})
        for name, (library.dense, size) in steps.items():
            if name in out[label]:
                continue  # finished in an earlier run
            library.reranker = Reranker(size) if size else None
            begin, values = time.time(), []
            for question, right in zip(table["question"], gold, strict=True):
                hits = [h.number for h in library.search("reader", question, 10).hits]
                values.append([recall(hits[:k], right) for k in (1, 5, 10)])
            values = np.array(values).mean(0).round(4).tolist()
            out[label][name] = dict(zip(("recall@1", "recall@5", "recall@10"), values, strict=True))
            print(label, name, out[label][name], round(time.time() - begin), "s", flush=True)
            OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main("large" in sys.argv)
