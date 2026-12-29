"""Let one model answer the fresh test questions as the online version does, with permissions on.

    python scripts/11_answer_test.py openai/gpt-oss-20b --first 20
    python scripts/11_answer_test.py gpt-oss-8k --url http://localhost:11434/v1 --parallel 2     (own GPU)

Every question is asked by an employee who may read the needed documents, and, where there is one, by an
employee who may read none of them. Every question is answered twice from the same search results:

before: the model reads 2,400 characters of each of the 8 documents.
after:  the same number of characters, spent on the best pieces of all 8 (src/company_assistant/reading.py).

It goes question by question, so that a stop at any time leaves complete pairs, and it goes on where it was.
The inputs come from `scripts/10_reading.py pack`. That is why this script needs neither the index nor a GPU
for the search, and why every model gets exactly the same text.
"""

import argparse
import asyncio
import gzip
import json
import os
import time
from pathlib import Path

from company_assistant.answer import ChatModel, Fallback, ModelError
from company_assistant.assistant import WORDS, Assistant
from company_assistant.library import Found, Hit

READINGS = Path("data/readings.jsonl.gz")


class SavedLibrary:
    """Gives out what the real search found for one question and one person."""

    def __init__(self, row: dict, way: str):
        self.person, self.readable = row["person"], row["readable"]
        self.hits = [Hit(**h) for h in row["found"]]
        self.shown = dict(zip([h.number for h in self.hits], row[way], strict=True))

    def search(self, person, question, k, extra_terms=()) -> Found:
        assert person == self.person
        return Found(self.hits[:k], self.readable)

    def text(self, person, number) -> str:
        return self.shown[number]

    def fit(self, person, question, numbers) -> None:
        return None  # calculated afterwards, in script 20


class SavedReading(Assistant):
    """The text was already chosen, by the old way or the new one."""

    def _shown(self, person, question, found):
        return [text for _, text in found]


class SavedWords:
    """Uses the search words that were written before, because the search was made with them."""

    def __init__(self, writer, words: list[str]):
        self.writer, self.words, self.replies = writer, words, []

    async def write(self, system: str, prompt: str) -> str:
        if system == WORDS:
            return json.dumps(self.words)
        self.replies.append(await self.writer.write(system, prompt))
        return self.replies[-1]


def file_of(model: str, way: str, who: str, folder: str = "results") -> Path:
    who = "" if who == "with_access" else "_outsiders"
    return Path(folder) / f"answers_new_{model.rsplit('/', 1)[-1]}_{way}{who}.jsonl"


def plan(
    first: int, who: list[str], ways: list[str], readings: Path = READINGS
) -> list[tuple[dict, str]]:
    """Question by question. What happens to people without access in the old way comes last."""
    rows: dict[str, dict[str, dict]] = {}
    with gzip.open(readings, "rt") as lines:
        for row in map(json.loads, lines):
            rows.setdefault(row["question_id"], {})[row["who"]] = row
    early, late = [], []
    for asked in list(rows.values())[:first]:
        for w in who:
            for way in ways:
                if w in asked:
                    last = w == "without_access" and way == "before"
                    (late if last else early).append((asked[w], way))
    return early + late


async def answer(writer, row: dict, way: str) -> dict:
    words = SavedWords(writer, row["words"])
    assistant = SavedReading(SavedLibrary(row, way), words)
    begin = time.time()
    reply = await assistant.ask(row["person"], row["question"])
    found = {h["number"] for h in row["found"]}
    return {
        "question_id": row["question_id"],
        "type": row["type"],
        "question": row["question"],
        "person": row["person"],
        "answer": reply.answer.text,
        "declined": reply.answer.declined,
        "not_stated": reply.answer.not_stated,
        "problems": [c.problem for c in reply.answer.claims if c.problem],
        "sources": [
            h["id"] for h in row["found"] if h["number"] in {s.number for s in reply.sources}
        ],
        "characters": sum(len(s.text) for s in reply.sources),
        "gold_found": len(found & set(row["gold"])),
        "gold": len(row["gold"]),
        "repaired": len(words.replies) > 1,
        "reply": words.replies[-1] if words.replies else "",
        "seconds": round(time.time() - begin, 1),
    }


async def main(a: argparse.Namespace) -> None:
    done = {}
    for way in a.ways:
        for who in a.who:
            path = file_of(a.model, way, who, a.out)
            lines = map(json.loads, path.open()) if path.exists() else ()
            done[way, who] = {row["question_id"] for row in lines}
    todo = [
        (row, way)
        for row, way in plan(a.first, a.who, a.ways, a.readings)
        if row["question_id"] not in done[way, row["who"]]
    ]
    chat = ChatModel(a.url, os.environ.get("MODEL_KEY", "unused"), a.model)
    chat.client.timeout = 600  # a small GPU of one's own is slower than the service
    writer = Fallback([chat], patience=a.patience)
    end, begin, count = time.time() + a.minutes * 60, time.time(), 0
    jobs, stopped = iter(todo), False

    async def work() -> None:
        nonlocal count, stopped
        for row, way in jobs:
            if stopped or time.time() > end:
                return
            try:
                line = await answer(writer, row, way)
            except ModelError as error:
                if error.wait:  # over a limit for longer than we want to wait
                    print("stopped:", error, error.wait, flush=True)
                    stopped = True
                    return
                # The online version would ask the next model here.
                line = {
                    "question_id": row["question_id"],
                    "type": row["type"],
                    "failed": str(error),
                }
            with file_of(a.model, way, row["who"], a.out).open("a") as file:
                file.write(json.dumps(line) + "\n")
            count += 1
            pace = (time.time() - begin) / count
            state = "failed" if "failed" in line else "declined" if line["declined"] else "answered"
            print(f"{count}/{len(todo)} {row['question_id']} {row['who']} {way}: {state}", end=", ")
            print(f"{pace:.0f} s each, {pace * (len(todo) - count) / 60:.0f} min left", flush=True)

    await asyncio.gather(*(work() for _ in range(a.parallel)))
    await chat.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--url", default="https://api.groq.com/openai/v1")
    parser.add_argument(
        "--ways", nargs="+", choices=("after", "before"), default=["after", "before"]
    )
    parser.add_argument(
        "--who", nargs="+", choices=("with_access", "without_access"),
        default=["with_access", "without_access"],
    )  # fmt: skip
    parser.add_argument("--first", type=int, default=1000)  # how many questions
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=100_000)
    parser.add_argument(
        "--patience", type=float, default=3600
    )  # seconds to wait for a used up limit
    parser.add_argument("--readings", type=Path, default=READINGS)
    parser.add_argument("--out", default="results")
    asyncio.run(main(parser.parse_args()))
