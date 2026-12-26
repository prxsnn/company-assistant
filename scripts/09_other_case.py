"""Does showing the evidence for the case stop answers about another case, and what does it cost?

    python scripts/09_other_case.py

Compares saved answers to the same questions, with the instructions from before and from now.
Reads results/answers_<writer>_<group>_<before|after>.jsonl, and grades if there are any.
"""

import json
from pathlib import Path

WRITERS = {"fresh120": "openai/gpt-oss-120b", "fresh20": "openai/gpt-oss-20b"}


def saved(name: str) -> dict[str, dict]:
    path = Path(f"results/answers_{name}.jsonl")
    rows = map(json.loads, path.open()) if path.exists() else []
    return {row["question_id"]: row for row in rows}


def state(row: dict) -> str:
    checks = [step for step in row["trace"] if step["step"] == "check"]
    if row["declined"]:
        return "declined"
    return "warned" if checks and checks[-1].get("not_stated") else "answered"


def is_right(grade: dict) -> bool:
    return grade["aligned"].lower().startswith("yes")


def main() -> None:
    out = {}
    for writer, model in WRITERS.items():
        for group in ("outsiders", "insiders"):
            name = f"{writer}_{group}"
            before, after = saved(f"{name}_before"), saved(f"{name}_after")
            both = [q for q in before if q in after]
            parts = {"": both}
            if group == "insiders":  # without a needed document, declining is right
                parts = {
                    ", needed document found": [q for q in both if after[q]["gold_found"]],
                    ", none found": [q for q in both if not after[q]["gold_found"]],
                }
            for part, asked in parts.items():
                row = {"questions": len(asked)}
                for label, rows in (("before", before), ("after", after)):
                    states = [state(rows[q]) for q in asked]
                    row[label] = {s: states.count(s) for s in ("declined", "warned", "answered")}
                    path = Path(f"results/grades_{name}_{label}.json")
                    if path.exists():
                        grades = json.loads(path.read_text())
                        right = [q in grades and is_right(grades[q]) for q in asked]
                        pairs = list(zip(states, right, strict=True))
                        row[label]["right answers"] = sum(r for s, r in pairs if s != "declined")
                        row[label]["wrong without a warning"] = pairs.count(("answered", False))
                out[f"{model}, {group}{part}"] = row
    models = list(WRITERS.values())
    for part in [key.removeprefix(models[0]) for key in out if key.startswith(models[0])]:
        rows = [out[model + part] for model in models]
        total = {"questions": sum(row["questions"] for row in rows)}
        for label in ("before", "after"):
            total[label] = {k: sum(r[label].get(k, 0) for r in rows) for k in rows[0][label]}
        out["both models" + part] = total
    text = json.dumps(out, indent=2)
    Path("results/other_case.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
