"""Are the reader lists themselves right? Checked against the original records, not against the filter.

    python scripts/21_permission_audit.py                    the lists in access/
    python scripts/21_permission_audit.py old/access         another version of them, for a comparison
    python scripts/21_permission_audit.py effect old/access old/people_for_questions.json
                                                            what people had been shown with the old lists

`03_leaks.py` asks the reader lists what is forbidden, and the filter uses the same lists. So it can never
notice a wrong list. This script starts from the records again and shares no code with `permissions.py`. It
works out for each of the 167 people which documents they may open, and compares every pair. Then it checks
rules that must hold however the lists are made:

- a document with a closing label ("restricted (security/legal)", "private") is never open to the company
- a label never gives a document a reader that its folder keeps out
- an email is only for the employees on it

Needs the clone of `01_permissions.py` (5 GB).
"""

import gzip
import json
import re
import sys
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from company_assistant.build import DOCUMENTS, download

ROOT = Path("data/eragrepo/r/generated_data")
RULES = yaml.safe_load(Path("permissions.yaml").read_text())
BOOK = yaml.safe_load((ROOT / "employee_directory.yaml").read_text())["departments"]
NAMES = "participants_internal mailbox_owner owner collaborators redwood_owner redwood_attendees author assignee reporter creator".split()
CLOSING = re.compile(r"restricted|private|confidential|team.only|\btrue\b|\byes\b", re.I)


def key(name: str) -> str:
    """Only the letters of a name without what stands in brackets, so 'Grace O'Connor (Sales)' is graceoconnor."""
    name = re.split(r"[(<\[]", name)[0].replace("Dr. ", "")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", name.lower())


STAFF = [
    (key(p["name"]), department, p["title"]) for department, some in BOOK.items() for p in some
]
PLACE = {name: n for n, (name, _, _) in enumerate(STAFF)}
LEADERS = np.array([title.startswith(("Chief", "VP")) for _, _, title in STAFF])


def group(name: str) -> np.ndarray:
    if name == "company":
        return np.ones(len(STAFF), dtype=bool)
    if name == "leadership":
        return LEADERS
    return np.array([department in RULES["groups"].get(name, ()) for _, department, _ in STAFF])


GROUP = {name: group(name) for name in [*RULES["groups"], "company", "leadership", "named"]}


def anyone_of(names) -> np.ndarray:
    return np.any([GROUP[n] for n in names if n], axis=0) if names else GROUP["named"]


def folder_of(path: str) -> list[str]:
    """Walks up from the document until a folder has a rule."""
    parts = path.split("/")[:-1]
    while parts and "/".join(parts) not in RULES["folders"]:
        parts.pop()
    return RULES["folders"].get("/".join(parts), [])


def labels(record: dict) -> list[str]:
    said = [str(record.get(f) or "").strip().lower() for f in RULES["label_fields"]]
    return [label for label in said if label not in RULES["open_labels"]]


def readers(path: str, record: dict) -> tuple[np.ndarray, np.ndarray]:
    """Who may read the document, and who could if it had no label."""
    named = np.zeros(len(STAFF), dtype=bool)
    for field in NAMES:
        value = record.get(field) or []
        for name in value if isinstance(value, list) else [value]:
            if isinstance(name, str) and key(name) in PLACE:
                named[PLACE[key(name)]] = True
    folder = folder_of(path)
    by_folder = anyone_of(folder)
    if not labels(record):
        return by_folder | named, by_folder | named
    few = {*RULES["restricted"], RULES["owner_teams"].get(record.get("owner_team"))} - {None}
    by_label = few if "company" in folder else few & set(folder)
    return anyone_of(by_label) | named, by_folder | named


def look(paths: list[str]) -> tuple[np.ndarray, np.ndarray, list]:
    may, folder, seen = [], [], []
    for path in paths:
        try:
            record = json.loads((ROOT / "sources" / path).read_text())
        except (OSError, ValueError):
            record = None
        a, b = readers(path, record) if record is not None else (GROUP["named"], GROUP["named"])
        may.append(np.packbits(a))
        folder.append(np.packbits(b))
        seen.append(labels(record) if record else [])
    return np.array(may), np.array(folder), seen


def main(access: str = "access") -> None:
    documents = pd.read_parquet(download(DOCUMENTS), columns=["doc_id", "source_type"])
    place = json.loads((ROOT / "uuid_index.json").read_text())
    paths = [place.get(i, "") for i in documents["doc_id"]]
    chunks = [paths[i : i + 4000] for i in range(0, len(paths), 4000)]
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(look, chunks))
    may = np.concatenate([p[0] for p in parts])
    by_folder = np.concatenate([p[1] for p in parts])
    seen = [labels for p in parts for labels in p[2]]
    # An id that belongs to two documents: the record describes only the one from its own source.
    wrong = np.array([p.split("/")[0] for p in paths]) != documents["source_type"].to_numpy()
    may[wrong] = by_folder[wrong] = 0

    with gzip.open(f"{access}/lists.json.gz", "rt") as file:
        lists = json.load(file)
    people = json.loads(Path(f"{access}/people.json").read_text())
    list_of = np.load(f"{access}/list_of.npz")["list_of"]
    order = [key(p["name"]) for p in people.values()]
    assert sorted(order) == sorted(PLACE) and len(PLACE) == len(STAFF)  # no two people share a name
    can = np.zeros((len(lists), len(STAFF)), dtype=bool)
    for person, p in people.items():
        own = {"company", f"@{person}", *p["groups"]}
        can[:, PLACE[key(p["name"])]] = [not own.isdisjoint(readers) for readers in lists]
    shipped = np.packbits(can, axis=1)[list_of]

    def pairs(bits: np.ndarray) -> int:
        return int(np.unpackbits(bits, axis=1).sum())

    everyone = np.packbits(GROUP["company"])
    closing = np.array([any(CLOSING.search(label) for label in some) for some in seen])
    email = np.array([p.startswith("gmail/") for p in paths])
    extra = shipped & ~may
    out = {
        "documents": len(may), "people": len(STAFF), "pairs compared": len(may) * len(STAFF),
        "pairs that may read": pairs(shipped),
        "shipped lists let in too many": {
            "pairs": pairs(extra), "documents": int(extra.any(1).sum()),
        },
        "shipped lists keep out too many": {
            "pairs": pairs(may & ~shipped), "documents": int((may & ~shipped).any(1).sum()),
        },
        "documents with a label that closes them": int(sum(map(bool, seen))),
        "of those, open to the whole company": int((shipped[closing] == everyone).all(1).sum()),
        "of those, readers that the folder keeps out": int((shipped & ~by_folder).any(1).sum()),
        "emails": int(email.sum()),
        "emails open to more than the employees on them": int(extra[email].any(1).sum()),
        "without a usable record, readable by nobody": int(wrong.sum()),
        "readable by no employee": int((~shipped.any(1)).sum()),
        "closing labels": dict(Counter(label[:60] for some in seen for label in some).most_common(12)),
    }  # fmt: skip
    name = "permission_audit" if access == "access" else "permission_audit_before"
    Path(f"results/{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def effect(old_access: str, old_people: str) -> None:
    """The searches of `03_leaks.py` again with the old lists, judged by the new ones. And the pages that the
    model had read in the answer test."""
    from company_assistant import questions
    from company_assistant.build import load_access
    from company_assistant.library import Library

    library = Library.load(Path("index"))
    right = library.permissions
    ids = [i for (i,) in library.db.execute("SELECT id FROM documents ORDER BY number")]
    table = questions.load(ids).set_index("question_id")
    library.permissions, _ = load_access(Path(old_access), None)
    asked, shown = Counter(), Counter()
    for row in json.loads(Path(old_people).read_text()):
        hits = library.search(row["person"], table.loc[row["question_id"], "question"], 10).hits
        asked[row["kind"]] += 1
        shown[row["kind"]] += not all(right.may_read(row["person"], h.number) for h in hits)
    read, closed = Counter(), Counter()
    with gzip.open("data/readings.jsonl.gz", "rt") as file:
        for row in map(json.loads, file):
            read[row["who"]] += 1
            closed[row["who"]] += not all(
                right.may_read(row["person"], h["number"]) for h in row["found"]
            )
    out = {
        "questions asked": asked, "of those, shown a page that its label closes": shown,
        "questions of the answer test": read, "of those, the model read such a page": closed,
    }  # fmt: skip
    Path("results/permission_audit_effect.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["effect"]:
        effect(*sys.argv[2:4])
    else:
        main(*sys.argv[1:2])
