"""What people see of documents they may not read, with three ways to apply permissions.

For every question two employees ask it: one who may read all of its documents, and one who may read
none of them. Both are drawn at random with a fixed seed. The names are in results/people_for_questions.json.
When the reader lists change, a person who still fits stays, so that older results can be compared.

This asks the same reader lists as the filter, so it tests the filter and not the lists. The lists have
their own test, 21_permission_audit.py.
"""

import json
from pathlib import Path

import numpy as np

from company_assistant import questions
from company_assistant.lexical import top
from company_assistant.library import FOUND, Library, spread

TOP = 10


def ranked(library: Library, question: str, allowed: np.ndarray | None) -> np.ndarray:
    words = library.lexical.scores(question)
    found = top(words, FOUND, allowed)
    if not len(found):
        return found
    score = 0.8 * words[found] / words[found].max()
    return found[np.argsort(-(score + 0.2 * spread(library.dense.scores(question, found))))]


def main() -> None:
    library = Library.load(Path("index"))
    ids = [i for (i,) in library.db.execute("SELECT id FROM documents ORDER BY number")]
    table = questions.load(ids)
    table = table[table["gold"].map(bool)]
    people = sorted(library.permissions.people)
    masks = {p: library.permissions.allowed(p) for p in people}
    rng = np.random.default_rng(42)
    names = Path("results/people_for_questions.json")
    saved = json.loads(names.read_text()) if names.exists() else []
    known = {(p["question_id"], p["kind"]): p["person"] for p in saved}
    ways = ("no permissions", "filter the best 10", "filter the best 100", "filter before choosing")
    recalls, counts = {w: [] for w in ways}, {w: [] for w in ways}
    leaked = {w: [] for w in ways}
    open_to_all, pairs = 0, []
    for q in table.itertuples():
        may = [p for p in people if masks[p][q.gold].all()]
        may_not = [p for p in people if not masks[p][q.gold].any()]
        if len(may) == len(people):
            open_to_all += 1
        everything = ranked(library, q.question, None)
        for kind, group in (("insider", may), ("outsider", may_not)):
            if not group or (kind == "insider" and not may_not):
                continue
            person = known.get((q.question_id, kind))
            if person not in group:
                person = str(rng.choice(group))
            mask = masks[person]
            before = library.search(person, q.question, TOP).hits
            lists = {
                ways[0]: everything[:TOP],
                ways[1]: [n for n in everything[:TOP] if mask[n]],
                ways[2]: [n for n in everything[:100] if mask[n]][:TOP],
                ways[3]: [h.number for h in before],
            }
            for way, found in lists.items():
                if kind == "insider":
                    recalls[way].append(questions.recall(list(found), q.gold))
                    counts[way].append(len(found))
                else:
                    leaked[way].append(
                        [sum(not mask[n] for n in found), bool({*found} & {*q.gold})]
                    )
            pairs.append({"question_id": q.question_id, "kind": kind, "person": person})
    out = {"questions": len(table), "open to every employee": open_to_all}
    for way in ways:
        seen = np.array(leaked[way])
        out[way] = {
            "insiders": len(recalls[way]),
            "recall@10 for insiders": round(float(np.mean(recalls[way])), 4),
            "results shown to insiders": round(float(np.mean(counts[way])), 2),
            "outsiders": len(seen),
            "outsiders shown a forbidden document": round(float((seen[:, 0] > 0).mean()), 4),
            "outsiders shown the answer document": round(float(seen[:, 1].mean()), 4),
        }
    Path("results/leaks.json").write_text(json.dumps(out, indent=2))
    names.write_text(json.dumps(pairs, indent=0))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
