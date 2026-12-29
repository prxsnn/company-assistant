"""Count what the answer test found: right answers before and after, the judge's mistakes, and the cause of
every wrong answer.

    python scripts/15_answer_report.py gpt-oss-20b-colab gemma4-judge qwen3.8-27b gpt-oss-20b-look2

The second judge steps in only where the first gave no grade, and shows how far two judges agree.
Needs the answers of script 11, the grades of scripts 13 and 16, data/readings.jsonl.gz and the index (for word rarity).
Asks no language model. Writes results/answer_report_<judge>.json and results/answer_causes_<judge>.csv.
"""

import gzip
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from company_assistant.answer import _CITE, _OTHER_CITE, Source, check
from company_assistant.lexical import Lexical
from company_assistant.permissions import Permissions
from company_assistant.questions import FILE
from facts import in_view, sign_test

RUNS = {
    "after": "after",
    "before": "before",
    "after_outsiders": "after",
    "before_outsiders": "before",
}
PEOPLE = Path("results/people_with_access.json")
NOTHING = "info_not_found"  # no document answers these, so declining is right


def share(right, draws: int = 5000) -> dict:
    """The share of right answers with its 95% range, from drawing the questions again."""
    right = np.asarray(right, float)
    many = right[np.random.default_rng(42).integers(0, len(right), (draws, len(right)))].mean(1)
    low, high = np.percentile(many, [2.5, 97.5])
    return {"n": len(right), "right": int(right.sum()), "share": round(right.mean() * 100, 1),
            "low": round(low * 100, 1), "high": round(high * 100, 1)}  # fmt: skip


def judge_check(grades: dict) -> dict:
    """The judge's grades for answers whose truth is known."""
    rows = [{**i, **grades[f"known:{i['id']}"]} for i in import_module("12_judge_check").made_up(24)
            if f"known:{i['id']}" in grades]  # fmt: skip
    out = {}
    for kind, group in pd.DataFrame(rows).groupby("kind"):
        out[kind] = {
            "answers": len(group),
            "judged right": int((group["aligned"].str.lower() == "yes").sum()),
        }
    return out


def agreement(first: dict, second: dict) -> dict:
    """How often two judges give the same grade to a real answer, and Cohen's kappa."""
    keys = [k for k in first.keys() & second.keys() if not k.startswith("known:")]
    a, b = (
        np.array([str(g[k]["aligned"]).lower() == "yes" for k in keys]) for g in (first, second)
    )
    same = float((a == b).mean())
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return {
        "answers": len(keys), "same": int((a == b).sum()), "share": round(same * 100, 1),
        "kappa": round(float((same - chance) / (1 - chance)), 2),
        "right by the first": int(a.sum()), "right by the second": int(b.sum()),
    }  # fmt: skip


def read_grades(judge: str) -> dict:
    lines = map(json.loads, Path(f"results/grades_new_{judge}.jsonl").open())
    return {g["key"]: g for g in lines if "failed" not in g}


def unreadable() -> set[str]:
    """Questions whose documents no employee at all may read in full, such as private files of people who
    are not in the staff directory. Nobody with access exists, so they can't test answers for one.
    """
    people = json.loads(PEOPLE.read_text())
    return {i for i, p in people.items() if p["why"].startswith("nobody may read all")}


def cause(row) -> str:
    """Where a wrong answer to an answerable question went wrong first.

    The facts are looked for in the text the model really got. When they all stood there, the search and the
    packing did their part, whichever document they came from.
    """
    if row["type"] == NOTHING:
        return "answered a question that no document answers"
    if row["nobody"]:
        return "no employee may open a needed document"
    if row["facts_seen"] == row["facts_all"]:
        return (
            "facts were there, model declined"
            if row["declined"]
            else "facts were there, model wrong"
        )
    if row["gold_found"] < row["gold"]:
        return "search missed a needed document"
    return "document found, facts not among the text shown"


def marked(a: dict, read: dict, way: str) -> tuple[bool, bool]:
    """Does the check of today, after decisions 43 and 44, warn about a saved reply? Did the model cite?"""
    sources = [
        Source(h["number"], h["title"], h["source"], h["changed"], text)
        for h, text in zip(read["found"], read[way], strict=True)
        if text
    ]
    answer = check(a["reply"], a["question"], sources)
    told = _OTHER_CITE.sub(r"[\1]", a["reply"]).partition("ANSWER:")[2]
    return not answer.supported or bool(answer.not_stated), bool(_CITE.search(told))


def second_look(model: str, table: pd.DataFrame, grades: dict) -> dict:
    """The same questions again, after the documents were put in a better order (script 17)."""
    path = Path(f"results/answers_new_{model}_after.jsonl")
    old = table[table["run"] == "after"].set_index("question_id")
    rows = {}
    for a in map(json.loads, path.open()):
        if a["question_id"] not in old.index:
            continue
        grade = grades.get(f"{path.stem}:{a['question_id']}", {}).get("aligned", "no").lower()
        right = a["type"] == NOTHING if a.get("declined") else grade == "yes"
        listed = a.get("gold", 0) > 0
        rows[a["question_id"]] = {
            "right": right, "declined": a.get("declined", False), "listed": listed,
            "found": listed and a["gold_found"] == a["gold"],
        }  # fmt: skip
    new = pd.DataFrame(rows).T
    before, after = old["right"].astype(bool), new["right"].astype(bool)[old.index]
    better, worse = int((after & ~before).sum()), int((before & ~after).sum())
    listed, found = new[new["listed"].astype(bool)], new[new["found"].astype(bool)]
    return {
        "before": share(before), "after": share(after), "better": better, "worse": worse,
        "sign test": round(sign_test(better, worse), 3), "declined": int(new["declined"].sum()),
        "all documents found": share(found["right"]),
        "a document missing": share(listed[~listed["found"].astype(bool)]["right"]),
        "found, but not right, and declined": int((~found["right"].astype(bool) & found["declined"].astype(bool)).sum()),
    }  # fmt: skip


def main(model: str, judge: str, second: str, new_order: str = "") -> None:
    gold = pd.read_parquet(FILE).set_index("question_id")
    first, others = read_grades(judge), read_grades(second)
    filled = [k for k in others if k not in first and f"_{model}_" in k]
    grades = {**{k: others[k] for k in filled}, **first}
    index = Lexical.load(Path("index/bm25"))
    permissions = Permissions.load(Path("index/permissions"))
    with gzip.open("data/readings.jsonl.gz", "rt") as file:
        readings = {(r["question_id"], r["who"]): r for r in map(json.loads, file)}

    rows, no_grade, nobody = [], [], unreadable()
    for run, way in RUNS.items():
        path = Path(f"results/answers_new_{model}_{run}.jsonl")
        who = "without_access" if "outsiders" in run else "with_access"
        for a in map(json.loads, path.open()):
            key, q = f"{path.stem}:{a['question_id']}", gold.loc[a["question_id"]]
            read = readings[a["question_id"], who]
            # The answers were written before decision 37. This person may no longer open a page that was
            # read, or that was needed.
            pages = [h["number"] for h in read["found"]]
            if who == "with_access" and a["question_id"] not in nobody:
                pages += read["gold"]
            closed = not all(permissions.may_read(read["person"], n) for n in pages)
            seen = in_view(index, q["question"], list(q["answer_facts"]), "\n".join(read[way]))
            if "failed" in a:  # no usable reply. Nobody would count that as an answer.
                right = False
            elif a["declined"]:
                right = a["type"] == NOTHING
            elif key in grades:
                right = grades[key]["aligned"].lower() == "yes"
            else:
                no_grade.append(key)
                continue
            told = "failed" not in a and not a["declined"]
            now, cites = marked(a, read, way) if told else (False, False)
            rows.append({
                "run": run, "question_id": a["question_id"], "type": a["type"], "right": right,
                "declined": a.get("declined", False), "failed": "failed" in a,
                "flagged": bool(a.get("problems") or a.get("not_stated")), "flagged_now": now, "cites": cites,
                "gold_found": len({h["number"] for h in read["found"]} & set(read["gold"])),
                "gold": len(read["gold"]), "facts_seen": sum(seen), "facts_all": len(seen),
                "nobody": who == "with_access" and a["question_id"] in nobody, "closed": closed,
                "facts_told": grades.get(key, {}).get("facts", 0),
            })  # fmt: skip
    table = pd.DataFrame(rows)
    out = {
        "model": model,
        "judge": judge,
        "judge on known answers": judge_check(first),
        "second judge on known answers": judge_check(others),
        "two judges": agreement(first, others),
        "graded by the second judge alone": filled,
        "no grade": no_grade,
    }

    if new_order:
        out["new order of the documents"] = second_look(new_order, table, grades)

    parts = {
        "change": table,
        "change, without questions that no employee can get an answer to": table[~table["nobody"]],
        "change, without answers from pages that a label closes (decision 37)": table[
            ~table["closed"]
        ],
    }
    for name, part in parts.items():
        pairs = part.pivot(index="question_id", columns="run", values="right")
        old, new = "before", "after"
        both = pairs[[old, new]].dropna().astype(bool)
        better, worse = int((both[new] & ~both[old]).sum()), int((both[old] & ~both[new]).sum())
        gain = both[new].to_numpy(float) - both[old].to_numpy(float)
        draws = gain[np.random.default_rng(42).integers(0, len(gain), (5000, len(gain)))].mean(1)
        out[name] = {
            "before": share(both[old]), "after": share(both[new]), "better": better, "worse": worse,
            "gain": round(gain.mean() * 100, 1), "range": [round(float(x) * 100, 1) for x in np.percentile(draws, [2.5, 97.5])],
            "sign test": round(sign_test(better, worse), 4),
        }  # fmt: skip
    for run, group in table.groupby("run"):
        told = group[~group["declined"] & ~group["failed"]]
        one = {"right": share(group["right"]), "declined": int(group["declined"].sum()),
               "no usable reply": int(group["failed"].sum()), "answered": len(told),
               "right among answered": share(told["right"]),
               "wrong and flagged": int((~told["right"] & told["flagged"]).sum()),
               "wrong and not flagged": int((~told["right"] & ~told["flagged"]).sum()),
               "right and flagged": int((told["right"] & told["flagged"]).sum())}  # fmt: skip
        one["the model cited no source"] = int((~told["cites"]).sum())
        one["warnings with the check of decision 44"] = {
            "wrong and flagged": int((~told["right"] & told["flagged_now"]).sum()),
            "wrong and not flagged": int((~told["right"] & ~told["flagged_now"]).sum()),
            "right and flagged": int((told["right"] & told["flagged_now"]).sum()),
            "right and not flagged": int((told["right"] & ~told["flagged_now"]).sum()),
        }
        answerable = group[group["type"] != NOTHING]
        answerable = answerable[answerable["gold"] > 0]  # 5 broad questions name no document
        found = answerable["gold_found"] == answerable["gold"]
        view = answerable["facts_seen"] == answerable["facts_all"]
        one["all documents found"] = share(answerable[found]["right"]) if found.any() else None
        one["a document missing"] = share(answerable[~found]["right"]) if (~found).any() else None
        one["all facts shown"] = share(answerable[view]["right"]) if view.any() else None
        one["read or needed a page that a label closes"] = int(group["closed"].sum())
        one["by type"] = {t: share(g["right"]) for t, g in group.groupby("type")}
        out[run] = one
    wrong = table[(table["run"].isin(["after", "before"])) & ~table["right"]].copy()
    wrong["cause"] = wrong.apply(cause, axis=1)
    out["causes"] = {r: g["cause"].value_counts().to_dict() for r, g in wrong.groupby("run")}
    out["causes and refusals, after"] = {
        c: g["declined"].value_counts().to_dict()
        for c, g in wrong[wrong["run"] == "after"].groupby("cause")
    }
    wrong.to_csv(f"results/answer_causes_{judge}.csv", index=False)
    Path(f"results/answer_report_{judge}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:5])
