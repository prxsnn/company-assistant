import json
import sqlite3
import threading

import numpy as np
import pytest

from company_assistant.build import count, join_shelves
from company_assistant.lexical import Lexical, build, rare
from company_assistant.library import Library
from company_assistant.permissions import Permissions
from company_assistant.rerank import DEEP, QUICK, Head, NoGpu
from company_assistant.text import terms

DOCUMENTS = [
    ("a", "confluence", "Travel policy", "Flights above 500 euro need approval.", ["company"]),
    ("b", "google_drive", "Salary bands", "The band for level 5 is 90k to 120k.", ["people"]),
    ("c", "gmail", "Offer for Kim", "Kim will get a salary of 118k.", ["@ana_diaz", "@bo_li"]),
    ("d", "slack", "eng", "The cache on dp-132-usw ran out of memory.", ["engineering"]),
]
PEOPLE = {
    "ana_diaz": {"name": "Ana Diaz", "groups": ["people"]},
    "bo_li": {"name": "Bo Li", "groups": ["engineering"]},
    "cy_ono": {"name": "Cy Ono", "groups": []},
}


def make(folder):
    db = sqlite3.connect(folder / "documents.db")
    db.execute(
        "CREATE TABLE documents (number INTEGER PRIMARY KEY, id TEXT, source TEXT, title TEXT, "
        "text TEXT, changed TEXT DEFAULT '', status TEXT DEFAULT '')"
    )
    rows = []
    for n, (id_, source, title, text, _) in enumerate(DOCUMENTS):
        db.execute(
            "INSERT INTO documents (number, id, source, title, text) VALUES (?, ?, ?, ?, ?)",
            (n, id_, source, title, text),
        )
        rows += [(n, t, c) for t, c in terms(f"{title}\n{text}").items()]
    db.commit()
    db.close()
    doc = np.array([r[0] for r in rows])
    term = np.array([r[1] for r in rows], dtype=np.uint64)
    count = np.array([r[2] for r in rows])
    length = np.bincount(doc, count).astype(np.float32)
    Lexical(build(doc, term, count, length), len(length), float(length.mean())).save(
        folder / "bm25"
    )
    lists = [d[4] for d in DOCUMENTS]
    Permissions(lists, np.arange(len(lists), dtype=np.int32), PEOPLE).save(folder / "permissions")


def opened(folder):
    return Library(
        folder / "documents.db",
        Lexical.load(folder / "bm25"),
        Permissions.load(folder / "permissions"),
    )


@pytest.fixture
def folder(tmp_path):
    make(tmp_path)
    return tmp_path


@pytest.fixture
def library(folder):
    return opened(folder)


def ids(library, person, question):
    return [h.id for h in library.search(person, question).hits]


def test_rarity_says_nothing_about_hidden_documents(library):
    [salary] = terms("salary")  # stands in b, which only Ana may read, and in c
    assert library.lexical.rarity(salary) == rare(2, 4)
    assert library.seen_by("bo_li").rarity(salary) == rare(1, 3)
    assert library.seen_by("ana_diaz").rarity(salary) == rare(2, 3)
    library.remove("c")
    assert library.seen_by("bo_li").rarity(salary) == rare(0, 2)


def test_a_view_of_everything_changes_no_score(library):
    everything = library.lexical.seen_by(np.ones(library.lexical.size, dtype=bool))
    question = "salary of Kim on dp-132-usw"
    assert np.allclose(
        library.lexical.scores(question), library.lexical.scores(question, everything)
    )


def test_each_person_finds_only_what_they_may_read(library):
    assert set(ids(library, "ana_diaz", "salary band of Kim")) == {"b", "c"}
    assert ids(library, "bo_li", "salary band of Kim") == ["c"]
    assert ids(library, "cy_ono", "salary band of Kim") == []


def test_an_unknown_person_finds_nothing_even_what_is_open_to_all(library):
    assert ids(library, "mallory", "travel policy") == []
    assert ids(library, "company", "travel policy") == []
    assert ids(library, "@ana_diaz", "salary") == []


def test_exact_technical_names_are_found_whole_and_in_parts(library):
    assert ids(library, "bo_li", "dp-132-usw") == ["d"]
    assert ids(library, "bo_li", "DP 132") == ["d"]


def test_a_new_document_is_found_at_once_and_only_by_its_readers(library):
    library.put("e", "slack", "Rocket", "The rocket launch is on Friday.", "2026-01-02", ["people"])
    assert ids(library, "ana_diaz", "rocket launch") == ["e"]
    assert ids(library, "bo_li", "rocket launch") == []


def test_an_edit_replaces_the_old_version(library):
    library.put("a", "confluence", "Travel policy", "Trains only.", "2026-01-02", ["company"])
    found = library.search("cy_ono", "travel policy flights approval").hits
    assert [(h.id, library.text("cy_ono", h.number)) for h in found] == [("a", "Trains only.")]


def test_a_removed_document_is_gone_from_search_and_from_the_disk(library, folder):
    library.put("c", "gmail", "Offer", "Kim gets 125k.", "2026-01-02", ["@ana_diaz"])
    assert library.remove("c") == 1
    assert "c" not in ids(library, "ana_diaz", "Kim offer salary")
    db = sqlite3.connect(folder / "documents.db")
    kept = db.execute("SELECT text FROM documents UNION ALL SELECT text FROM changes").fetchall()
    assert not any("Kim" in (text or "") for (text,) in kept)


def test_the_text_of_a_removed_document_is_gone_from_the_file_itself(library, folder):
    library.put("e", "gmail", "Plan", "the merger codename is bluebird " * 400, "", ["@bo_li"])
    library.share("e", ["@ana_diaz"])
    file = folder / "documents.db"
    assert b"bluebird" in file.read_bytes()
    library.remove("e")
    assert b"bluebird" not in file.read_bytes()


def test_access_taken_away_during_a_search_still_counts(library, monkeypatch):
    real = library._keyword

    def slow(*args):
        library.share("c", [])  # happens after the search has asked who may read what
        return real(*args)

    monkeypatch.setattr(library, "_keyword", slow)
    assert ids(library, "bo_li", "Kim salary") == []


def test_taking_access_away_works_at_once_even_for_a_number_already_found(library):
    number = library.search("bo_li", "Kim salary").hits[0].number
    assert library.text("bo_li", number)
    library.share("c", ["@ana_diaz"])
    assert ids(library, "bo_li", "Kim salary") == []
    assert library.text("bo_li", number) is None


def test_a_restart_keeps_edits_removals_and_readers(library, folder):
    library.put("e", "slack", "Rocket", "The rocket launch is on Friday.", "2026-01-02", ["people"])
    library.share("e", ["engineering"])
    library.remove("a")
    library.share("b", ["company"])
    library.db.close()
    again = opened(folder)
    assert ids(again, "bo_li", "rocket") == ["e"] and ids(again, "ana_diaz", "rocket") == []
    assert ids(again, "cy_ono", "travel policy") == []
    assert ids(again, "cy_ono", "salary bands") == ["b"]


def test_a_new_document_scores_as_it_would_after_a_rebuild(library):
    text = "Flights above 500 euro need approval."
    library.put("x", "confluence", "Travel policy", text, "2026-01-02", ["company"])
    scores = {h.id: h.score for h in library.search("cy_ono", "flights approval").hits}
    assert scores["x"] == pytest.approx(scores["a"], rel=1e-4)


def test_the_yes_or_no_list_and_the_single_check_agree(library):
    permissions = library.permissions
    for person in [*PEOPLE, "mallory"]:
        allowed = permissions.allowed(person).tolist()
        assert allowed == [permissions.may_read(person, n) for n in range(len(DOCUMENTS))]


def test_reader_lists_are_stored_as_plain_json(folder):
    assert json.loads((folder / "permissions/lists.json").read_text())[0] == ["company"]


def test_the_index_built_in_shelves_equals_one_built_at_once(tmp_path):
    rows = [
        (n, id_, source, title, text) for n, (id_, source, title, text, _) in enumerate(DOCUMENTS)
    ]
    _, shelves, lengths = count(rows)
    for n, arrays in enumerate(shelves):
        for kind, array in zip(("doc", "word", "times"), arrays, strict=True):
            array.tofile(tmp_path / f"{n}.{kind}")
    length = np.array(lengths, dtype=np.float32)
    joined = join_shelves(tmp_path, length)
    whole = build(*(np.concatenate([s[i] for s in shelves]) for i in range(3)), length)
    assert all(np.array_equal(joined[k], whole[k]) for k in whole)


class Pairs:
    """A second look that likes one word, and writes down what it had to read."""

    def __init__(self, look, instead=None):
        self.look, self.instead, self.read = look, instead, []

    def scores(self, query, passages):
        if self.instead:
            raise NoGpu
        self.read = passages
        return np.array([float("memory" in p) for p in passages])


def test_the_deep_look_reads_two_passages_and_keeps_the_better_one(library):
    class Meaning:  # says that the passage nearest in meaning begins at the word "ran"
        def scores(self, question, documents):
            return np.zeros(len(documents), dtype=np.float32)

        def nearest(self, question, documents):
            return [21 if d == 3 else 0 for d in documents]

    library.dense = Meaning()
    library.reranker = Pairs(DEEP)
    found = library.search("bo_li", "cache or flights approval", k=2)
    assert len(library.reranker.read) == 2 * 2
    assert found.hits[0].id == "d"


def test_without_a_free_gpu_the_quick_look_takes_over(library):
    small = Pairs(QUICK)
    library.reranker = Pairs(DEEP, instead=small)
    assert len(library.search("bo_li", "cache or flights approval", k=2).hits) == 2
    assert len(small.read) == 2


def test_fit_reads_only_what_the_person_may_open(library):
    assert library.fit("bo_li", "cache memory", [2, 3]) is None  # switched off
    library.judge = Pairs(QUICK)
    names = {i: n for n, i in enumerate("abcd")}
    may = [n for n in names.values() if library.may_read("bo_li", n)]
    closed = [n for n in names.values() if n not in may]
    assert may and closed
    assert library.fit("bo_li", "cache memory", may + closed) is not None
    assert len(library.judge.read) == len(may)
    assert library.fit("bo_li", "cache memory", closed) is None


def test_the_last_layers_of_the_small_model_by_hand():
    head = Head.__new__(Head)  # without the download
    head.first, head.last = np.eye(2, dtype=np.float32), np.array([[1.0], [0.0]], dtype=np.float32)
    head.scale, head.shift, head.plus = np.float32([2, 2]), np.float32([0.5, 0]), np.float32([10])
    tokens = np.array([[[1, -1], [9, 9]], [[-1, 1], [9, 9]]], dtype=np.float32)
    # GELU makes 0.84 and -0.16 of 1 and -1. The norm makes 1 and -1 of these. Then 2 x (+-1) + 0.5 + 10.
    assert head(tokens).reshape(-1) == pytest.approx([12.5, 8.5], abs=1e-3)


def test_two_edits_at_once_leave_one_version(library):
    """An old version that stays alive would keep its old readers."""
    for _ in range(100):
        ready = threading.Barrier(2)

        def edit(reader, ready=ready):
            ready.wait()
            library.put("a", "slack", "Plan", "walrus", "", [reader])

        writers = [threading.Thread(target=edit, args=(r,)) for r in ("people", "engineering")]
        [w.start() for w in writers]
        [w.join() for w in writers]
        assert ids(library, "ana_diaz", "walrus") + ids(library, "bo_li", "walrus") == ["a"]
