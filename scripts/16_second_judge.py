"""Let a second judge grade the same answers, several in one request, because a free plan allows few requests.

    python scripts/16_second_judge.py groq:qwen/qwen3.8-27b gemma4-judge

The order is mixed: known answers, old and new ones. So a run that a limit stops is still a fair sample.
Answers that the first judge failed on come first. Writes results/grades_new_<judge>.jsonl.
"""

import asyncio
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

from batching import Batch, as_json
from company_assistant.answer import ModelError, effort

SIZE = 6


async def main(judge: str, first_judge: str) -> None:
    module = import_module("13_judge_answers")
    out = Path(f"results/grades_new_{judge.rsplit('/', 1)[-1]}.jsonl")
    done = {json.loads(line)["key"] for line in out.open()} if out.exists() else set()
    lines = map(json.loads, Path(f"results/grades_new_{first_judge}.jsonl").open())
    failed = {g["key"] for g in lines if "failed" in g}
    items = [i for i in module.to_grade() if "outsiders" not in i["key"]]
    items = [items[i] for i in np.random.default_rng(3).permutation(len(items))]
    items.sort(key=lambda i: i["key"] not in failed)
    items = [i for i in items if i["key"] not in done]
    log = lambda line: print(line[:250], flush=True)  # noqa: E731
    batch = Batch(judge, SIZE, 90, log, max_tokens=2500, **effort(judge))
    for start in range(0, len(items), SIZE):
        some = items[start : start + SIZE]
        text = "\n\n".join(
            f"### item_{n}\nQuery: {i['query']}\nGold answer: {i['gold']}\nFacts:\n"
            + "\n".join(f"- {f}" for f in i["facts"]) + f"\nCandidate answer: {i['answer']}"
            for n, i in enumerate(some, 1)
        )  # fmt: skip
        try:
            grades = as_json(await batch.call(module.RULES, text))
        except ModelError as error:
            print("stopped:", error)
            break
        except (ValueError, TypeError) as error:
            print("skipped:", type(error).__name__, error)
            continue
        with out.open("a") as file:
            for n, i in enumerate(some, 1):
                if f"item_{n}" in grades:
                    file.write(json.dumps({"key": i["key"], **grades[f"item_{n}"]}) + "\n")
        print(f"{start + len(some)}/{len(items)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:3]))
