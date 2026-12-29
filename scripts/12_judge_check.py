"""Can the AI judge be trusted? Give it answers whose truth is known, before anybody believes its grades.

    python scripts/12_judge_check.py groq:qwen/qwen3.8-27b [questions]

For practice questions, four kinds of answers are made by rule, without a language model:

right         the benchmark's facts, one after the other. Other words than the gold answer, same content.
half          only the first half of the facts. The judge must count them.
other case    the right answer to another question of the same type.
wrong number  the gold answer with every number changed.

The judge gets them mixed and does not know which is which. Writes results/judge_check_<model>.json.
"""

import asyncio
import json
import re
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from batching import Batch, as_json
from company_assistant.answer import ModelError, effort
from company_assistant.questions import FILE, SEED

RULES = import_module("05_judge").RULES


def other_numbers(text: str, rng) -> str:
    """Every number becomes another one with as many digits."""

    def change(found: re.Match) -> str:
        old = found[0]
        while (
            new := "".join(str(rng.integers(0 if i else 1, 10)) for i in range(len(old)))
        ) == old:
            pass
        return new

    return re.sub(r"\d+", change, text)


def practice() -> pd.DataFrame:
    """The same part of the questions that every choice was made on, never the test part."""
    table, rng = pd.read_parquet(FILE), np.random.default_rng(SEED)
    picked = []
    for _, group in table.groupby("question_type"):
        picked += rng.permutation(group.index)[: round(0.4 * len(group))].tolist()
    return table.loc[picked]


def made_up(n: int) -> list[dict]:
    every, rng = practice(), np.random.default_rng(7)
    size = every["answer_facts"].map(len)
    # Short ones, because the free plan of the judge reads few tokens a minute.
    table = every[size.between(2, 8) & (every["gold_answer"].map(len) <= 700)]
    table = table[table["question_type"] != "info_not_found"]
    table = table.iloc[rng.permutation(len(table))]
    items = []
    for q in table.head(n).itertuples():
        facts = list(q.answer_facts)
        near = every[
            (every["question_type"] == q.question_type) & (every["question_id"] != q.question_id)
        ]
        other = near.iloc[int(rng.integers(len(near)))]
        half = len(facts) // 2
        items.append((q, "right", " ".join(facts), "yes", len(facts)))
        items.append((q, "half", " ".join(facts[:half]), None, half))
        items.append((q, "other case", other["gold_answer"], "no", 0))
        if len(re.findall(r"\d+", q.gold_answer)) >= 2:
            items.append((q, "wrong number", other_numbers(q.gold_answer, rng), "no", None))
    order = rng.permutation(len(items))
    return [
        {"id": f"item_{k:03d}", "question_id": items[i][0].question_id, "kind": items[i][1],
         "query": items[i][0].question, "gold": items[i][0].gold_answer, "facts": list(items[i][0].answer_facts),
         "answer": items[i][2], "truth": items[i][3], "count": items[i][4]}
        for k, i in enumerate(order)
    ]  # fmt: skip


async def main(model: str, n: int) -> None:
    out = Path(f"results/judge_check_{model.rsplit('/', 1)[-1]}.json")
    grades = json.loads(out.read_text())["grades"] if out.exists() else {}
    items = made_up(n)
    options = {"max_tokens": 3000, **effort(model)}
    batch = Batch(model, 10, 30, lambda line: print(line[:200], flush=True), **options)
    todo = [i for i in items if i["id"] not in grades]
    for start in range(0, len(todo), 10):
        some = todo[start : start + 10]
        text = "\n\n".join(
            f"### {i['id']}\nQuery: {i['query']}\nGold answer: {i['gold']}\nFacts:\n"
            + "\n".join(f"- {f}" for f in i["facts"]) + f"\nCandidate answer: {i['answer']}"
            for i in some
        )  # fmt: skip
        try:
            grades |= as_json(await batch.call(RULES, text))
        except (ModelError, ValueError, TypeError) as error:
            print("stopped:", type(error).__name__, error)
            break
    rows = [{**i, **grades[i["id"]]} for i in items if i["id"] in grades]
    table = pd.DataFrame(rows)
    table["yes"] = table["aligned"].str.lower().str.startswith("yes")
    result = {}
    for kind, group in table.groupby("kind"):
        row = {"answers": len(group), "judged right": int(group["yes"].sum())}
        known = group[group["count"].notna()]  # here `facts` is what the judge counted
        if len(known):
            row["facts counted right"] = int((known["facts"] == known["count"]).sum())
            row["off by"] = round(float((known["facts"] - known["count"]).mean()), 2)
        result[kind] = row
    out.write_text(json.dumps({"model": model, "result": result, "grades": grades}, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24))
