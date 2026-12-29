"""Grade saved answers with a model from another maker, using the benchmark's own instructions.

python scripts/05_judge.py <name> [model]
"""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from batching import Batch, as_json
from company_assistant.answer import ModelError, effort
from company_assistant.questions import FILE

RULES = """You are a precise and detail-oriented answer evaluator. For each item you get a query, a \
gold answer, a list of facts, and a candidate answer.

"aligned": does the candidate answer agree with the gold answer?
- It must give loosely the same information. The core aspects that the query asks for must be \
addressed and must not conflict with the gold answer.
- Specific quantities that both mention must match.
- It does not need every detail of the gold answer, but nothing critical to the question may be missing.
- More details or related information are fine if they do not lead to an incorrect conclusion.
- Do not penalize style.
"facts": how many of the listed facts does the candidate answer contain without contradicting them?

Reply with one JSON object only, with every item id as a key:
{"<id>": {"reason": "<at most 15 words>", "aligned": "yes" or "no", "facts": <number>}, ...}"""


async def main(name: str, model: str) -> None:
    gold = pd.read_parquet(FILE).set_index("question_id")
    rows = [json.loads(line) for line in Path(f"results/answers_{name}.jsonl").open()]
    out = Path(f"results/grades_{name}.json")
    grades = json.loads(out.read_text()) if out.exists() else {}
    small = model.startswith("groq:")  # its free plan reads 8,000 tokens a minute
    size = 12 if small else 20
    options = {"max_tokens": 3000, **effort(model)} if small else {"reasoning": {"effort": "low"}}
    batch = Batch(model, size, 20, lambda line: print(line[:300], flush=True), **options)
    for r in rows:
        if "failed" in r:  # the model gave no usable reply, and nobody counts that as an answer
            r.update(declined=False, problems=[], answer="")
            grades[r["question_id"]] = {
                "reason": "no reply", "aligned": "no", "facts": 0, "share": 0.0, "judge": "rule",
            }  # fmt: skip
        elif r["declined"]:
            # The benchmark says that a plain "not answerable" is right for these questions.
            right = r["type"] == "info_not_found"
            grades[r["question_id"]] = {
                "reason": "declined",
                "aligned": "yes" if right else "no",
                "facts": int(right),
                "share": float(right),
                "judge": "rule",
            }
    todo = [r for r in rows if r["question_id"] not in grades]
    for i in range(0, len(todo), size):
        items = []
        for r in todo[i : i + size]:
            g = gold.loc[r["question_id"]]
            facts = "\n".join(f"- {f}" for f in g["answer_facts"])
            items.append(
                f"### {r['question_id']}\nQuery: {r['question']}\nGold answer: {g['gold_answer']}\n"
                f"Facts:\n{facts}\nCandidate answer: {r['answer']}"
            )
        try:
            new = as_json(await batch.call(RULES, "\n\n".join(items)))
        except (ModelError, ValueError, TypeError) as error:
            print("skipped:", type(error).__name__, error)
            break
        for r in todo[i : i + size]:
            if r["question_id"] in new:
                g = new[r["question_id"]]
                total = len(gold.loc[r["question_id"], "answer_facts"])
                share = min(float(g["facts"]) / max(total, 1), 1.0)
                grades[r["question_id"]] = {**g, "share": round(share, 3), "judge": model}
        out.write_text(json.dumps(grades, indent=0))
    if not grades:
        return
    table = pd.DataFrame(
        [{**r, **grades[r["question_id"]]} for r in rows if r["question_id"] in grades]
    )
    table["right"] = table["aligned"].str.lower().str.startswith("yes")
    table["flagged"] = table["problems"].map(bool)
    print(
        table.groupby("type")
        .agg(n=("right", "size"), right=("right", "mean"), facts=("share", "mean"))
        .round(3)
    )
    print(
        "all",
        len(table),
        "right",
        round(table["right"].mean(), 4),
        "facts",
        round(table["share"].mean(), 4),
    )
    print(pd.crosstab(table["right"], [table["declined"], table["flagged"]]))
    rng = np.random.default_rng(42)
    right = table["right"].to_numpy(float)
    print(
        np.percentile(
            right[rng.integers(0, len(right), (5000, len(right)))].mean(1), [2.5, 97.5]
        ).round(3)
    )


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "z-ai/glm-5.3:free"))
