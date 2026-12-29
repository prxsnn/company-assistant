"""Does the assistant answer from a document about another case? Try three checks that make it decline.

    python scripts/20_same_case.py pack                      inputs of the new test, needs the index
    python scripts/20_same_case.py ask MODEL --url URL       the second check, on a GPU: a model compares
    python scripts/20_same_case.py fit                       the third check, needs the index
    python scripts/20_same_case.py choose                     on the 189 questions whose errors were read
    python scripts/20_same_case.py warn                      the same score as a warning only
    python scripts/20_same_case.py test                       once, on questions that this model never answered

Why: in 42 of 121 cases it should have declined and answered. The check of `answer.py` asks the model for
details with a quote. The code looks whether the quote stands in a source, but not whether it says the
same as the detail. A reply without any detail passes as well.

words: code only. How much of the question, by the weight of its rare words, stands in the best source that
       the answer names? Too little means another case.
model: one more question to the same model, with nothing but the named sources: is this the same case?

fit:   the ranking model has read question and source together, and its score is thrown away after sorting. How
       high is it for the best source that the answer names? Low means that nothing here really fits.
Left out: cases whose person may not open one of the documents since the reader lists were corrected
(decision 37). The answers were written before.

Fixed before any result of `ask` or of a new question: a check may cost at most 5% of the right answers on the 189 questions.
Of those that keep to it, take the one that stops the most answers that should have been declined. The new
test then says whether it holds.

Fixed on Dec 29, 2026, also before any new answer was seen: `fit 2.15` goes to the new test next to the chosen
one. It costs 5 of 99 right answers, 5.05%, and so misses the rule by a hair (5 of 102 when no case is left
out), but stops three times as many wrong ones as `words 0.45`. It goes into the product only if it costs at
most 5% of the right answers on the new questions, and stops more than the chosen one there.

What came out: both ways cost 6 of 86 right answers there, 7.0%. So neither makes the assistant decline. The
score is shown as a warning instead (`warn`, decision 48).
"""

import argparse
import asyncio
import gzip
import json
import os
import re
import time
from importlib import import_module
from pathlib import Path

import numpy as np

from company_assistant.answer import LOWEST_FIT, ChatModel, ModelError, named
from company_assistant.text import terms

OLD, NEW = Path("data/readings.jsonl.gz"), Path("data/readings_retest.jsonl.gz")
CHOICE, FIT = Path("results/same_case_new.json"), Path("results/same_case_new_fit.json")
PRACTICE, RETEST = "gpt-oss-20b-colab", "gpt-oss-20b-retest"
LIMITS = (0.4, 0.45, 0.5, 0.55, 0.6)
SCORES = (1.9, 1.95, 2.0, 2.05, 2.1, 2.15, 2.2, 2.25, 2.3, 2.35, 2.4)
MOST_LOST, ALSO = 0.05, "fit 2.15"
SAME = """An assistant answered a question from an employee with the sources below. Many documents in the \
company look alike, so check whether these sources are about the case that the question asks about.

List every detail of the question that says which case it is: customer, person, project, product, feature, \
incident, place, time, and what happened. For each, write what the sources say: "same", "different: <what \
they say>" or "not mentioned". A similar event, feature or customer is different. Other words for the same \
thing are the same.
Then write one last line:
VERDICT: SAME if a source is clearly about the case and gives what is asked,
VERDICT: OTHER if they are about another case, or do not give what is asked."""


def readings(path: Path) -> dict:
    with gzip.open(path, "rt") as lines:
        return {(r["question_id"], r["who"]): r for r in map(json.loads, lines)}


def answers(model: str, path: Path):
    """Every reply that was not a refusal, with what the model had read."""
    read = readings(path)
    for who, end in (("with_access", ""), ("without_access", "_outsiders")):
        file = Path(f"results/answers_new_{model}_after{end}.jsonl")
        for a in map(json.loads, file.open()):
            if "failed" not in a:
                yield f"{file.stem}:{a['question_id']}", who, a, read[a["question_id"], who]


def shown(row: dict) -> list[str]:
    """The model never saw a document of which nothing was worth reading, so numbers skip those."""
    return [
        f"{h['title']}{', last changed ' + h['changed'] if h['changed'] else ''}\n{text}"
        for h, text in zip(row["found"], row["after"], strict=True)
        if text
    ]


def covered(row: dict, reply: str) -> float:
    rarity, sources = row["rarity"], shown(row)
    asked = set(rarity)
    best = [
        sum(rarity[t] for t in asked & {str(t) for t in terms(sources[n - 1])})
        for n in named(reply, len(sources))
    ]
    return max(best, default=0.0) / (sum(rarity.values()) or 1.0)


def pack() -> None:
    """Practice questions that no answer had been written for, 50 documents ranked as online without a GPU."""
    r = import_module("10_reading")
    b = r.Benchmark()
    extra = json.loads(Path("results/extra_terms.json").read_text())
    old = [p for p in Path("results").glob("answers_*.jsonl") if "_new_" not in p.name]
    seen = {json.loads(line)["question_id"] for p in old for line in p.open()}
    count = 0
    with gzip.open(NEW, "wt") as file:
        for i in b.part("dev"):
            for who in ("with_access", "without_access"):
                row = r.saved_hits("large", who).get(i)
                if i in seen or not row:
                    continue
                q, view = b.table.loc[i], b.library.seen_by(row["person"])
                found = [b.library.hit(n, s) for n, s in row["hits"][: r.READ]]
                texts = [b.library.text(row["person"], h.number) for h in found]
                assert None not in texts
                documents = [(h.score, t) for h, t in zip(found, texts, strict=True)]
                line = {
                    "question_id": i, "who": who, "person": row["person"], "type": q.question_type,
                    "question": q.question, "words": extra.get(i, []), "readable": row["readable"],
                    "found": [h.__dict__ for h in found], "gold": sorted(set(map(int, q.gold))),
                    "after": r.WAYS[r.NOW](view, q.question, documents),
                    "rarity": rarity(view, q.question),
                }  # fmt: skip
                file.write(json.dumps(line) + "\n")
                count += 1
    rows = list(readings(OLD).values())
    with gzip.open(OLD, "wt") as file:  # the rarity of the words, so that the GPU needs no index
        for row in rows:
            row["rarity"] = rarity(b.library.seen_by(row["person"]), row["question"])
            file.write(json.dumps(row) + "\n")
    print(count, "new,", len(rows), "old")


def rarity(view, question: str) -> dict[str, float]:
    return {str(t): round(float(view.rarity(t)), 5) for t in terms(question)}


def fit() -> None:
    """The score of the large ranking model for each named source: its passages by words and by meaning.

    With the weights as they are. With 8 bits a tenth of the signal is lost (area 0.84, not 0.89).
    """
    from company_assistant.rerank import FULL, Reranker

    library = import_module("10_reading").Benchmark().library
    may, model = library.permissions.may_read, Reranker(FULL)
    out = json.loads(FIT.read_text()) if FIT.exists() else {}
    for name, path in ((PRACTICE, OLD), (RETEST, NEW)):
        if not Path(f"results/answers_new_{name}_after.jsonl").exists():
            continue
        for key, who, a, row in answers(name, path):
            if key in out:
                continue
            person, needed = row["person"], row["gold"] if who == "with_access" else []
            line = {
                "open": all(may(person, n) for n in [h["number"] for h in row["found"]] + needed)
            }
            view = library.seen_by(person)
            seen = [h["number"] for h, text in zip(row["found"], row["after"], strict=True) if text]
            use = np.array([seen[n - 1] for n in named(a["reply"], len(seen))], dtype=int)
            if not a["declined"] and len(use):
                texts = library._passages(a["question"], view, use, nearest=True)
                line["fit"] = round(float(model.scores(a["question"], texts).max()), 3)
            out[key] = line
            FIT.write_text(json.dumps(out, indent=0))
    print(len(out), "cases,", sum(not c["open"] for c in out.values()), "left out")


async def ask(a: argparse.Namespace) -> None:
    out = Path("results/same_case_new_replies.jsonl")
    done = {json.loads(line)["key"] for line in out.open()} if out.exists() else set()
    todo = [
        x
        for model, path in ((RETEST, NEW), (PRACTICE, OLD))
        for x in answers(model, path)
        if x[0] not in done and not x[2]["declined"]
    ]
    chat, end, jobs = ChatModel(a.url, "unused", a.model), time.time() + a.minutes * 60, iter(todo)
    chat.client.timeout = 600

    async def work() -> None:
        for count, (key, _, answer, row) in enumerate(jobs, 1):
            if time.time() > end:
                return
            sources = shown(row)
            use = named(answer["reply"], len(sources)) or range(1, 4)
            text = "\n\n".join(f"[{n}] {sources[n - 1]}" for n in use if n <= len(sources))
            text = f"Sources:\n\n{text}\n\nQuestion: {answer['question']}\n\nAnswer: {answer['answer']}"
            try:
                line = {"key": key, "reply": await chat.write(SAME, text)}
            except ModelError as error:
                line = {"key": key, "failed": str(error)}
            with out.open("a") as file:
                file.write(json.dumps(line) + "\n")
            if count % 10 == 0:
                print(count, "checked by this worker,", len(todo), "in all", flush=True)

    await asyncio.gather(*(work() for _ in range(a.parallel)))
    await chat.close()


def table(model: str, path: Path, judge: str, closed: bool = False) -> list[dict]:
    report = import_module("15_answer_report")
    grades, nobody = report.read_grades(judge), report.unreadable()
    fits = json.loads(FIT.read_text())
    file = Path("results/same_case_new_replies.jsonl")
    verdict = {}
    for line in map(json.loads, file.open()) if file.exists() else ():
        last = re.findall(r"VERDICT:\W*(SAME|OTHER)", line.get("reply", ""))
        verdict[line["key"]] = last[-1] if last else None
    rows = []
    for key, who, a, row in answers(model, path):
        if not (closed or fits[key]["open"]):
            continue
        i = a["question_id"]
        rows.append({
            "known": who == "with_access" and a["type"] != report.NOTHING and i not in nobody,
            "declined": a["declined"], "right": grades.get(key, {}).get("aligned") == "yes",
            "words": covered(row, a["reply"]), "model": verdict.get(key),
            "fit": fits[key].get("fit", -99.0),
        })  # fmt: skip
    return rows


def ways() -> dict:
    out = {"as it is": lambda r: False}
    for limit in LIMITS:
        out[f"words {limit}"] = lambda r, m=limit: r["words"] < m
        out[f"words {limit} and model"] = lambda r, m=limit: (
            r["words"] < m and r["model"] == "OTHER"
        )
        out[f"words {limit} or model"] = lambda r, m=limit: r["words"] < m or r["model"] == "OTHER"
    for limit in SCORES:
        out[f"fit {limit}"] = lambda r, m=limit: r["fit"] < m
    return out | {"model": lambda r: r["model"] == "OTHER"}


def count(rows: list[dict], stop) -> dict:
    cut = [r | {"declined": r["declined"] or stop(r)} for r in rows]
    yes, no = ([r for r in cut if r["known"] == k] for k in (True, False))
    refused = [sum(r["declined"] for r in part) for part in (yes, no)]
    return {
        "right answers left": sum(r["right"] and not r["declined"] for r in yes), "could be answered": len(yes),
        "wrong answers left there": sum(not r["right"] and not r["declined"] for r in yes),
        "should be declined": len(no), "were declined": refused[1],
        "precision of declining": round(refused[1] / max(sum(refused), 1), 3),
        "recall of declining": round(refused[1] / max(len(no), 1), 3),
    }  # fmt: skip


def choose(judge: str) -> None:
    rows = table(PRACTICE, OLD, judge)
    asked = any(r["model"] for r in rows)
    tried = {n: count(rows, stop) for n, stop in ways().items() if asked or "model" not in n}
    left = tried["as it is"]["right answers left"] * (1 - MOST_LOST)
    good = [n for n, c in tried.items() if c["right answers left"] >= left]
    best = max(good, key=lambda n: (tried[n]["were declined"], tried[n]["right answers left"]))
    CHOICE.write_text(json.dumps({"practice": tried, "chosen": best}, indent=1))
    for name, c in tried.items():
        print(f"{name:20s}", *c.values(), "<- chosen" if name == best else "")


def test(judge: str) -> None:
    saved = json.loads(CHOICE.read_text())
    use = {n: ways()[n] for n in dict.fromkeys(["as it is", saved["chosen"], ALSO])}
    for part, closed in (("new questions", False), ("new questions, none left out", True)):
        rows = table(RETEST, NEW, judge, closed)
        saved[part] = {n: count(rows, stop) for n, stop in use.items()}
    CHOICE.write_text(json.dumps(saved, indent=1))
    print(json.dumps(saved["new questions"], indent=1))


def warn(judge: str) -> None:
    """The same score as a warning, which takes no answer away. The limit stays as it was fixed for the test."""
    report = import_module("15_answer_report")
    grades, fits, saved = report.read_grades(judge), json.loads(FIT.read_text()), {}
    for part, model, path in (("practice", PRACTICE, OLD), ("new questions", RETEST, NEW)):
        for who in ("with_access", "without_access"):
            rows = [
                (
                    a["declined"], grades.get(key, {}).get("aligned") == "yes",
                    not a["declined"] and report.marked(a, row, "after")[0],
                    fits[key].get("fit", 99.0) < LOWEST_FIT,
                )
                for key, w, a, row in answers(model, path)
                if w == who and fits[key]["open"]
            ]  # fmt: skip
            line = {"asked": len(rows), "declined": sum(r[0] for r in rows)}
            for name, mark in (("before", lambda r: r[2]), ("now", lambda r: r[2] or r[3])):
                left = [(right, mark(r)) for r in rows if not r[0] for right in [r[1]]]
                line[name] = {
                    "wrong without a warning": sum(not right and not m for right, m in left),
                    "wrong with a warning": sum(not right and m for right, m in left),
                    "right without a warning": sum(right and not m for right, m in left),
                    "right with a warning": sum(right and m for right, m in left),
                }
            saved[f"{part}, {who}"] = line
            print(part, who, json.dumps(line))
    CHOICE.write_text(
        json.dumps(json.loads(CHOICE.read_text()) | {"as a warning": saved}, indent=1)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("pack", "ask", "fit", "choose", "test", "warn"))
    parser.add_argument("model", nargs="?", default="gpt-oss-20b-retest")
    parser.add_argument("--judge", default="gemma4-judge")
    parser.add_argument("--url", default=os.environ.get("MODEL_URL", "http://localhost:11434/v1"))
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=100_000)
    a = parser.parse_args()
    if a.step == "pack":
        pack()
    elif a.step == "fit":
        fit()
    elif a.step == "ask":
        asyncio.run(ask(a))
    else:
        {"choose": choose, "test": test, "warn": warn}[a.step](a.judge)
