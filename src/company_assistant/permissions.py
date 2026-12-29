"""Who may read which document.

Every document points to one list of readers, and thousands of documents share a list. For a person,
it is enough to check each distinct list once. That gives one yes or no for each document in about a
millisecond, before any search result is chosen.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import yaml

COMPANY, NAMED = "company", "named"


def slug(name: str) -> str:
    """'Grace O'Connor (Sales) <grace@...>' and 'grace_oconnor' both become 'grace_oconnor'."""
    name = re.sub(r"[(<\[].*", "", name).strip().removeprefix("Dr. ")
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[\s.\-]+", "_", re.sub(r"['’`]", "", plain).lower()).strip("_")


class Rules:
    def __init__(self, path: Path):
        self.config = yaml.safe_load(path.read_text())
        self.folders = {k.split("/")[0]: {} for k in self.config["folders"]}
        for folder, groups in self.config["folders"].items():
            self.folders[folder.split("/")[0]][folder] = groups

    def readers(self, path: str, record: dict) -> tuple[str, ...]:
        """Groups and people that may read a document. `path` is its place in the source."""
        source = path.split("/")[0]
        folder = max(
            (f for f in self.folders[source] if path.startswith(f"{f}/")), key=len, default=None
        )
        groups = set([] if folder is None else self.config["folders"][folder])
        if self.closed(record):
            few = {
                *self.config["restricted"],
                self.config["owner_teams"].get(record.get("owner_team")),
            }
            # A label may only take readers away. Someone the folder keeps out does not get in through it.
            groups = few - {None} if COMPANY in groups else groups & few
        readers = groups - {NAMED}
        if COMPANY in readers:
            return (COMPANY,)
        return tuple(sorted(readers | {f"@{p}" for p in named_people(record)}))

    def closed(self, record: dict) -> bool:
        """Does a label on the document ask for fewer readers than its folder has?

        The labels are free text, such as "restricted (security/legal)". So the list in the file names the
        labels that ask for nothing, and every other one closes the document, also one nobody has seen yet.
        """
        labels = (record.get(field) for field in self.config["label_fields"])
        return any(str(v or "").strip().lower() not in self.config["open_labels"] for v in labels)

    def groups_of(self, department: str, title: str) -> set[str]:
        found = {g for g, members in self.config["groups"].items() if department in members}
        if any(title.startswith(t) for t in self.config["leadership_titles"]):
            found.add("leadership")
        return found


PEOPLE_FIELDS = (
    "participants_internal",
    "mailbox_owner",
    "owner",
    "collaborators",
    "redwood_owner",
    "redwood_attendees",
    "author",
    "assignee",
    "reporter",
    "creator",
)


def named_people(record: dict) -> set[str]:
    found = set()
    for field in PEOPLE_FIELDS:
        value = record.get(field) or []
        names = value if isinstance(value, list) else [value]
        found |= {slug(n) for n in names if isinstance(n, str)}
    return {n for n in found if "_" in n}  # a first name alone does not identify anyone


class Permissions:
    def __init__(self, lists: list[list[str]], list_of: np.ndarray, people: dict[str, dict]):
        self.lists, self.list_of, self.people = lists, list_of, people
        self._where: dict[str, list[int]] = {}
        for number, readers in enumerate(lists):
            for reader in readers:
                self._where.setdefault(reader, []).append(number)

    def allowed(self, person: str) -> np.ndarray:
        """One yes or no for each document. An unknown person may read nothing."""
        open_lists = np.zeros(len(self.lists), dtype=bool)
        if person in self.people:
            for reader in {COMPANY, f"@{person}", *self.people[person]["groups"]}:
                open_lists[self._where.get(reader, [])] = True
        return open_lists[self.list_of]

    def may_read(self, person: str, document: int) -> bool:
        if person not in self.people:
            return False
        readers = {COMPANY, f"@{person}", *self.people[person]["groups"]}
        return not readers.isdisjoint(self.lists[self.list_of[document]])

    def set(self, document: int, readers: list[str]) -> None:
        """Replace the readers of a document, or give readers to the next new one."""
        self.lists.append(sorted(readers))
        for reader in readers:
            self._where.setdefault(reader, []).append(len(self.lists) - 1)
        if document == len(self.list_of):
            self.list_of = np.append(self.list_of, np.int32(0))
        self.list_of[document] = len(self.lists) - 1

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "list_of.npy", self.list_of)
        (folder / "lists.json").write_text(json.dumps(self.lists))
        (folder / "people.json").write_text(json.dumps(self.people, indent=1))

    @classmethod
    def load(cls, folder: Path) -> Permissions:
        return cls(
            json.loads((folder / "lists.json").read_text()),
            np.load(folder / "list_of.npy"),
            json.loads((folder / "people.json").read_text()),
        )
