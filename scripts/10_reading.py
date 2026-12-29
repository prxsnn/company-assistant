"""What does the model get to read, and are the facts for the answer in it?

    python scripts/10_reading.py people                  who asks each question, and the fresh test questions
    python scripts/10_reading.py search fresh large      saves what the search finds, about 15 s a question
    python scripts/10_reading.py compare dev             facts in view, for many ways of choosing the text
    python scripts/10_reading.py compare test            once, the old way and the chosen one
    python scripts/10_reading.py pack                    the inputs of the answer test (scripts/11_answer_test.py)

A fact of the benchmark is "in view" when at least 70% of its words stand in the text that the model gets
from the needed documents. Rare words count more, and words of the question do not count. No language model
is asked, so the check costs nothing and gives the same number each time.
"""

import argparse
import gzip
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from company_assistant import questions
from company_assistant.library import Library
from company_assistant.reading import share_room
from company_assistant.rerank import LARGE, Reranker, best_passage
from facts import in_view, sign_test

FIRST = import_module("02_search").FIRST  # these results were measured with the older small model

READ, ROOM = 8, 19_200
PEOPLE = Path("results/people_with_access.json")
FRESH = Path("results/fresh_test_questions.json")
READINGS = Path("data/readings.jsonl.gz")


def windows(size: int, documents: int = READ):
    """The same number of characters of each document: the stretch with the most words of the question."""

    def choose(index, question, found):
        return [best_passage(index, question, text, size) for _, text in found[:documents]]

    return choose


def room(characters: int = ROOM, **more):
    """The best pieces of all documents together."""
    return lambda index, question, found: share_room(index, question, found, characters, **more)


BEFORE, NOW = "before: 2,400 characters of each document", "now: the best pieces of all documents"
WAYS = {
    BEFORE: windows(2400),
    NOW: room(),
    "4,000 characters of each document": windows(4000),
    "6,000 characters of each document": windows(6000),
    "4,800 characters of the first 4 documents": windows(4800, 4),
    "best pieces, 9,600 characters together": room(9600),
    "best pieces, 14,400 characters together": room(14_400),
    "best pieces, 28,800 characters together": room(28_800),
    "best pieces of 400 characters": room(size=400),
    "best pieces of 1,200 characters": room(size=1200),
    "best pieces, by the words of the question alone": room(document=0.0),
    "best pieces, the document counts 30%": room(document=0.3),
    "best pieces, the document counts 70%": room(document=0.7),
    "the whole text of all 8 documents": lambda index, question, found: [t for _, t in found],
}


class Benchmark:
    def __init__(self, second_look: Reranker | None = None):
        self.library = Library.load(Path("index"), second_look)
        rows = self.library.db.execute("SELECT id FROM documents ORDER BY number")
        self.ids = [i for (i,) in rows]
        self.table = questions.load(self.ids).set_index("question_id")

    def part(self, name: str) -> list[str]:
        if name == "fresh":
            return json.loads(FRESH.read_text())["questions"]
        return self.table.index[self.table["part"] == name].tolist()


def hits_file(size: str, who: str) -> Path:
    return Path(f"data/hits_{size}_{who}.jsonl")


def saved_hits(size: str, who: str = "with_access") -> dict[str, dict]:
    path = hits_file(size, who)
    return {r["id"]: r for r in map(json.loads, path.open())} if path.exists() else {}


def people() -> None:
    """Each question is asked by an employee who may read all the documents that answer it.

    When the reader lists change, a person who still fits stays, so that older results can be compared.
    """
    b = Benchmark()
    staff = sorted(b.library.permissions.people)
    may = {p: b.library.permissions.allowed(p) for p in staff}
    used = json.loads(Path("results/people_for_questions.json").read_text())
    known = {(p["question_id"], p["kind"]): p["person"] for p in used}
    before = json.loads(PEOPLE.read_text()) if PEOPLE.exists() else {}
    rng, plan = np.random.default_rng(2026), {}
    for q in b.table.itertuples():
        able = [p for p in staff if q.gold and may[p][q.gold].all()]
        asked = before.get(q.Index, {}).get("with_access")
        if asked in able or (asked and not q.gold):
            who = asked
            why = "may read all needed documents" if q.gold else "no document answers it"
        elif (q.Index, "insider") in known:
            who, why = known[q.Index, "insider"], "may read all needed documents"
        elif able:
            who, why = str(rng.choice(able)), "may read all needed documents"
        elif q.gold:
            n = [int(may[p][q.gold].sum()) for p in staff]
            who = staff[int(np.argmax(n))]
            why = f"nobody may read all, this one may read {max(n)} of {len(q.gold)}"
        else:
            who, why = str(rng.choice(staff)), "no document answers it"
        plan[q.Index] = {
            "part": q.part, "type": q.question_type, "with_access": who, "why": why,
            "without_access": known.get((q.Index, "outsider")),
        }  # fmt: skip
    PEOPLE.write_text(json.dumps(plan, indent=0))

    # Fresh: test questions for which no answer had been written before December 26, 2026.
    old = [p for p in Path("results").glob("answers_*.jsonl") if "_new_" not in p.name]
    seen = {json.loads(line)["question_id"] for p in old for line in p.open()}
    fresh = b.table[(b.table["part"] == "test") & ~b.table.index.isin(seen)]
    fresh = fresh.iloc[np.random.default_rng(2026).permutation(len(fresh))]
    kinds = fresh.groupby("question_type")
    rank = (kinds.cumcount() + 0.5) / kinds["question"].transform("count")
    fresh = fresh.iloc[np.argsort(rank.to_numpy(), kind="stable")]
    about = (
        "Test questions that no answer had been written for before December 26, 2026, "
        "the same share of every type in every stretch of the list (seed 2026)"
    )
    FRESH.write_text(json.dumps({"about": about, "questions": fresh.index.tolist()}, indent=0))
    print(len(plan), "questions,", len(fresh), "fresh ones in the test part")


def search(part: str, size: str, who: str, threads: int) -> None:
    b = Benchmark(Reranker(LARGE if size == "large" else FIRST, threads))
    plan = json.loads(PEOPLE.read_text())
    extra = json.loads(Path("results/extra_terms.json").read_text())
    for i in b.part(part):
        person = plan[i][who]
        if not person or i in saved_hits(size, who):
            continue
        found = b.library.search(person, b.table.loc[i, "question"], 50, extra.get(i, []))
        row = {
            "id": i, "person": person, "readable": found.readable,
            "hits": [[h.number, h.score] for h in found.hits],
        }  # fmt: skip
        with hits_file(size, who).open("a") as file:
            file.write(json.dumps(row) + "\n")


def compare(part: str, size: str) -> None:
    b = Benchmark()
    index, hits = b.library.lexical, saved_hits(size)
    ways = WAYS if part == "dev" else {k: WAYS[k] for k in (BEFORE, NOW, list(WAYS)[-1])}
    share = {way: [] for way in ways}
    length = {way: [] for way in ways}
    asked, found_share, kinds, limit = [], [], [], []
    for i in b.part(part):
        q = b.table.loc[i]
        if not q.gold or i not in hits:
            continue
        rows = [b.library._row(n) for n, _ in hits[i]["hits"][:READ]]
        numbers = [n for n, _ in hits[i]["hits"][:READ]]
        documents = [(s, r[3]) for (_, s), r in zip(hits[i]["hits"], rows, strict=False)]
        if not in_view(index, q.question, q.answer_facts, ""):
            continue
        view = b.library.seen_by(hits[i]["person"])
        for way, choose in ways.items():
            shown = choose(view, q.question, documents)
            needed = [
                f"{rows[k][2]}\n{text}"
                for k, text in enumerate(shown)
                if numbers[k] in q.gold and text
            ]
            facts = in_view(index, q.question, q.answer_facts, "\n".join(needed))
            share[way].append(float(np.mean(facts)))
            length[way].append(sum(map(len, shown)))
        whole = [b.library._row(n) for n in q.gold]
        whole = "\n".join(f"{r[2]}\n{r[3]}" for r in whole)
        limit.append(float(np.mean(in_view(index, q.question, q.answer_facts, whole))))
        asked.append(i)
        kinds.append(q.question_type)
        found_share.append(questions.recall(numbers, q.gold))
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(asked), (10_000, len(asked)))
    values = {way: np.array(v) for way, v in share.items()}
    out = {
        "questions": len(asked),
        "second look": size,
        "needed documents among the 8": round(float(np.mean(found_share)), 4),
        # The rest of the facts is worded so differently that this check cannot see them.
        "facts in the needed documents, as if the search were perfect": round(
            float(np.mean(limit)), 4
        ),
        "facts in view": {
            way: {
                "share": round(float(v.mean()), 4),
                "interval": np.percentile(v[draws].mean(1), [2.5, 97.5]).round(4).tolist(),
                "characters": round(float(np.mean(length[way]))),
            }
            for way, v in values.items()
        },
    }
    gain = values[NOW] - values[BEFORE]
    out["now minus before"] = {
        "difference": round(float(gain.mean()), 4),
        "interval": np.percentile(gain[draws].mean(1), [2.5, 97.5]).round(4).tolist(),
        "questions with more facts": int((gain > 0).sum()),
        "with fewer": int((gain < 0).sum()),
        "chance of this if the change did nothing": sign_test(
            int((gain > 0).sum()), int((gain < 0).sum())
        ),
    }
    names = np.array(kinds)
    out["by type of question, before and now"] = {
        kind: [int((names == kind).sum())]
        + [round(float(values[w][names == kind].mean()), 3) for w in (BEFORE, NOW)]
        for kind in sorted(set(kinds))
    }
    path = Path("results/reading.json")
    saved = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**saved, f"{part}, {size}": out}, indent=1))
    print(json.dumps(out, indent=1))


def pack() -> None:
    """Everything that the answer test needs, so that it can run on another computer without the index."""
    b = Benchmark()
    extra = json.loads(Path("results/extra_terms.json").read_text())
    count = 0
    with gzip.open(READINGS, "wt") as file:
        for who in ("with_access", "without_access"):
            hits = saved_hits("large", who)
            for i in b.part("fresh"):
                if i not in hits:
                    continue
                q, row = b.table.loc[i], hits[i]
                found = [b.library.hit(n, s) for n, s in row["hits"][:READ]]
                texts = [b.library.text(row["person"], h.number) for h in found]
                assert None not in texts  # this person may read each of them
                documents = [(h.score, t) for h, t in zip(found, texts, strict=True)]
                index = b.library.seen_by(row["person"])
                line = {
                    "question_id": i, "who": who, "person": row["person"], "type": q.question_type,
                    "question": q.question, "words": extra.get(i, []), "readable": row["readable"],
                    "found": [h.__dict__ for h in found], "gold": sorted(set(map(int, q.gold))),
                    "before": WAYS[BEFORE](index, q.question, documents),
                    "after": WAYS[NOW](index, q.question, documents),
                }  # fmt: skip
                file.write(json.dumps(line) + "\n")
                count += 1
    print(count, "questions,", READINGS.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("people", "search", "compare", "pack"))
    parser.add_argument("part", nargs="?", choices=("dev", "test", "fresh"), default="dev")
    parser.add_argument("size", nargs="?", choices=("small", "large"), default="small")
    parser.add_argument(
        "who", nargs="?", choices=("with_access", "without_access"), default="with_access"
    )
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    if a.step == "people":
        people()
    elif a.step == "search":
        search(a.part, a.size, a.who, a.threads)
    elif a.step == "compare":
        compare(a.part, a.size)
    else:
        pack()
