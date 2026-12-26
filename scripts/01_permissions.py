"""Read the original records of the benchmark, and work out readers and dates once.

Needs `git clone https://github.com/onyx-dot-app/EnterpriseRAG-Bench data/eragrepo/r` (5 GB). The result
is small and part of this repository, so nobody else has to run this.
"""

import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from company_assistant.build import DOCUMENTS, download, save_access
from company_assistant.permissions import Permissions, Rules, slug

ROOT = Path("data/eragrepo/r/generated_data")
RULES = Rules(Path("permissions.yaml"))
CHANGED = ("last_updated", "updated_at", "last_modified", "last_email_at", "recorded_at")
CREATED = ("created_at", "first_email_at", "recorded_at", "first_message_ts")


def day(record: dict, fields: tuple[str, ...]) -> str:
    for field in fields:
        found = re.match(r"\d{4}-\d{2}-\d{2}", str(record.get(field, "")))
        if found:
            return found.group(0)
    return ""


def read(paths: list[str]) -> list[tuple]:
    out = []
    for path in paths:
        try:
            record = json.loads((ROOT / "sources" / path).read_text())
        except (OSError, ValueError):
            out.append((path, None, "", "", ""))
            continue
        status = str(record.get("status", "")) if path.startswith("confluence") else ""
        readers = RULES.readers(path, record)
        out.append((path, readers, day(record, CREATED), day(record, CHANGED), status))
    return out


def people() -> dict[str, dict]:
    book = yaml.safe_load((ROOT / "employee_directory.yaml").read_text())["departments"]
    return {
        slug(p["name"]): {
            "name": p["name"],
            "title": p["title"],
            "department": department,
            "groups": sorted(RULES.groups_of(department, p["title"])),
        }
        for department, members in book.items()
        for p in members
    }


def main() -> None:
    place = json.loads((ROOT / "uuid_index.json").read_text())
    documents = pd.read_parquet(download(DOCUMENTS), columns=["doc_id", "source_type"])
    paths = [place.get(i, "") for i in documents["doc_id"]]
    chunks = [paths[i : i + 4000] for i in range(0, len(paths), 4000)]
    with ProcessPoolExecutor(3) as pool:
        rows = [r for part in pool.map(read, chunks) for r in part]
    table = pd.DataFrame(rows, columns=["path", "readers", "created", "changed", "status"])
    # Four ids belong to two documents. The path says which one the record describes.
    wrong = table["path"].str.split("/").str[0] != documents["source_type"]
    unreadable = table["readers"].isna() | wrong
    print("without a usable record, readable by nobody:", int(unreadable.sum()))
    table.loc[unreadable, "readers"] = [()] * int(unreadable.sum())
    lists = {r: n for n, r in enumerate(dict.fromkeys(table["readers"]))}
    book = people()
    permissions = Permissions(
        [list(r) for r in lists], table["readers"].map(lists).to_numpy(np.int32), book
    )
    save_access(Path("access"), permissions, table)
    share = {
        name: round(float(permissions.allowed(name).mean()), 4)
        for name in ("ava_chen", "noah_patel", "marissa_cole", "laura_bennett", "nobody")
    }
    summary = {
        "documents": len(table),
        "distinct reader lists": len(lists),
        "people": len(book),
        "readable by everyone": round(float((table["readers"] == ("company",)).mean()), 4),
        "share each person can read": share,
        "groups": Counter(g for p in book.values() for g in p["groups"]),
        "with a date": round(float((table["changed"] != "").mean()), 4),
    }
    Path("results/permissions.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
