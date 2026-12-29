"""Grade the answers of scripts/11_answer_test.py with an open model from another maker, one at a time.

    python scripts/13_judge_answers.py gemma4-judge --url http://localhost:11434/v1 --parallel 2

First it gets answers whose truth is known (scripts/12_judge_check.py), so that its mistakes can be counted.
Then it grades every new answer. It never learns which model wrote an answer, or by which way of reading.
A refusal needs no judge: it is right only when no document answers the question.
Writes results/grades_new_<judge>.jsonl, and goes on where it was after a stop.
"""

import argparse
import asyncio
import json
import os
import time
from importlib import import_module
from pathlib import Path

import httpx
import pandas as pd

from batching import as_json
from company_assistant.questions import FILE

RULES = import_module("05_judge").RULES


def to_grade() -> list[dict]:
    items = [{**i, "key": f"known:{i['id']}"} for i in import_module("12_judge_check").made_up(24)]
    gold = pd.read_parquet(FILE).set_index("question_id")
    for path in sorted(Path("results").glob("answers_new_*.jsonl")):
        for row in map(json.loads, path.open()):
            if "failed" in row or row["declined"]:
                continue
            g = gold.loc[row["question_id"]]
            items.append(
                {
                    "key": f"{path.stem}:{row['question_id']}", "query": row["question"],
                    "gold": g["gold_answer"], "facts": list(g["answer_facts"]), "answer": row["answer"],
                }
            )  # fmt: skip
    return items


async def main(a: argparse.Namespace) -> None:
    out = Path(f"results/grades_new_{a.judge.rsplit('/', 1)[-1]}.jsonl")
    done = {json.loads(line)["key"] for line in out.open()} if out.exists() else set()
    todo = [i for i in to_grade() if i["key"] not in done]
    client = httpx.AsyncClient(
        base_url=a.url, timeout=600,
        headers={"Authorization": f"Bearer {os.environ.get('MODEL_KEY', 'unused')}"},
    )  # fmt: skip
    end, begin, count, jobs = time.time() + a.minutes * 60, time.time(), 0, iter(todo)

    async def work() -> None:
        nonlocal count
        for item in jobs:
            if time.time() > end:
                return
            facts = "\n".join(f"- {f}" for f in item["facts"])
            text = (
                f"### item\nQuery: {item['query']}\nGold answer: {item['gold']}\nFacts:\n{facts}\n"
                f"Candidate answer: {item['answer']}"
            )
            body = {
                "model": a.judge, "temperature": 0, "max_tokens": 400, "reasoning_effort": "none",
                "messages": [{"role": "system", "content": RULES}, {"role": "user", "content": text}],
            }  # fmt: skip
            row = {"key": item["key"]}
            try:
                reply = await client.post("/chat/completions", json=body)
                reply.raise_for_status()
                row |= next(
                    iter(as_json(reply.json()["choices"][0]["message"]["content"]).values())
                )
            except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as error:
                row["failed"] = f"{type(error).__name__} {error}"[:200]
            with out.open("a") as file:
                file.write(json.dumps(row) + "\n")
            count += 1
            if count % 10 == 0:
                left = (time.time() - begin) / count * (len(todo) - count) / 60
                print(f"{count}/{len(todo)} graded, {left:.0f} min left", flush=True)

    await asyncio.gather(*(work() for _ in range(a.parallel)))
    await client.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("judge")
    parser.add_argument("--url", default="http://localhost:11434/v1")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=100_000)
    asyncio.run(main(parser.parse_args()))
