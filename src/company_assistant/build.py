"""Build the search index from the public documents.

    python -m company_assistant.build                     # all 511,962: 3 minutes on 4 cores
    python -m company_assistant.build --documents 30000   # a small one, to try things

The small one keeps every document that a benchmark question needs, and fills up with random others.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sqlite3
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .dense import DIMENSIONS, NAME, pack, passages
from .lexical import Lexical, build
from .permissions import Permissions
from .text import clean, terms

DATASET = "onyx-dot-app/EnterpriseRAG-Bench"
DOCUMENTS, QUESTIONS = "data/documents/test.parquet", "data/questions/test.parquet"
STEP = 4000
SHELVES = 16  # the postings are sorted in this many parts, so that they never have to fit in memory
Rows = list[tuple[int, str, str, str, str]]  # number, id, source, title, content


def download(file: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET, file, repo_type="dataset"))


def read(file: Path, keep: np.ndarray | None) -> Iterator[Rows]:
    """The documents in steps, numbered from 0. `keep` lists the wanted rows of the file."""
    row = number = 0
    for batch in pq.ParquetFile(file).iter_batches(STEP):
        columns = [batch[c].to_pylist() for c in ("doc_id", "source_type", "title", "content")]
        wanted = range(len(columns[0]))
        if keep is not None:
            first, last = np.searchsorted(keep, [row, row + len(columns[0])])
            wanted = keep[first:last] - row
        rows = [
            (number + n, columns[0][i], columns[1][i], columns[2][i], columns[3][i] or "")
            for n, i in enumerate(wanted)
        ]
        row += len(columns[0])
        number += len(rows)
        if rows:
            yield rows


def count(rows: Rows) -> tuple:
    """Cleaned rows for the database, and (document, term, count) for the index."""
    cleaned, docs, words, counts, lengths = [], [], [], [], []
    for number, id_, source, title, content in rows:
        text = clean(source, content)
        found = terms(f"{title}\n{text}")
        cleaned.append((number, id_, source, title, text))
        docs.append(np.full(len(found), number, dtype=np.int32))
        words.append(np.fromiter(found.keys(), dtype=np.uint64, count=len(found)))
        counts.append(np.fromiter(found.values(), dtype=np.uint16, count=len(found)))
        lengths.append(sum(found.values()))
    doc, word, times = np.concatenate(docs), np.concatenate(words), np.concatenate(counts)
    # Term ids are spread evenly over 64 bits, so the first four bits choose the shelf.
    order = np.argsort(word, kind="stable")
    doc, word, times = doc[order], word[order], times[order]
    edges = np.searchsorted(word >> np.uint64(60), np.arange(SHELVES + 1, dtype=np.uint64))
    shelves = [
        (doc[a:b], word[a:b], times[a:b]) for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    return cleaned, shelves, lengths


def embed(job: tuple[str, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Vectors of the passages of some documents, and how many passages each one has."""
    from model2vec import StaticModel

    model = StaticModel.from_pretrained(NAME, dimensionality=DIMENSIONS)
    db = sqlite3.connect(f"file:{job[0]}?mode=ro", uri=True)
    query = "SELECT title, text FROM documents WHERE number >= ? AND number < ? ORDER BY number"
    rows = iter(db.execute(query, job[1:]))
    sizes, vectors = [], []
    while batch := [row for _, row in zip(range(2000), rows, strict=False)]:
        cut = [[f"{title}\n{p}" for p in passages(text)] for title, text in batch]
        sizes += [len(c) for c in cut]
        texts = [t for c in cut for t in c]
        vectors.append(pack(model.encode(texts, use_multiprocessing=False, max_length=None)))
    return np.array(sizes), np.vstack(vectors)


def in_order(pool: ProcessPoolExecutor, steps: Iterator[Rows], ahead: int = 8) -> Iterator[tuple]:
    """Results in order, with only a few steps in memory at a time."""
    waiting = []
    for rows in steps:
        waiting.append(pool.submit(count, rows))
        if len(waiting) > ahead:
            yield waiting.pop(0).result()
    for future in waiting:
        yield future.result()


def sample(size: int, documents: Path) -> np.ndarray:
    ids = pq.read_table(documents, columns=["doc_id"])["doc_id"].to_pandas()
    needed = {i for ids_ in pd.read_parquet(download(QUESTIONS))["expected_doc_ids"] for i in ids_}
    must = np.flatnonzero(ids.isin(needed))
    others = np.setdiff1d(np.arange(len(ids)), must)
    extra = np.random.default_rng(42).choice(others, max(size - len(must), 0), replace=False)
    return np.sort(np.concatenate([must, extra]))


def write_index(folder: Path, steps: Iterator[Rows], workers: int, say=print) -> None:
    """Everything except the permissions: the text, the keyword index and the vectors."""
    folder.mkdir(parents=True)
    db = sqlite3.connect(folder / "documents.db")
    db.execute(
        "CREATE TABLE documents (number INTEGER PRIMARY KEY, id TEXT, source TEXT, title TEXT, "
        "text TEXT, changed TEXT DEFAULT '', status TEXT DEFAULT '')"
    )
    insert = "INSERT INTO documents (number, id, source, title, text) VALUES (?, ?, ?, ?, ?)"
    lengths: list[int] = []
    (folder / "shelves").mkdir()
    files = [
        [(folder / f"shelves/{n}.{kind}").open("wb") for kind in ("doc", "word", "times")]
        for n in range(SHELVES)
    ]
    with ProcessPoolExecutor(workers) as pool:
        for rows, shelves, length in in_order(pool, steps):
            with db:
                db.executemany(insert, rows)
            for targets, arrays in zip(files, shelves, strict=True):
                for target, array in zip(targets, arrays, strict=True):
                    array.tofile(target)
            lengths += length
        for target in (t for targets in files for t in targets):
            target.close()
        db.execute("CREATE INDEX by_id ON documents(id)")
        db.commit()
        db.close()
        say(f"{len(lengths)} documents cleaned")
        edges = np.linspace(0, len(lengths), 2 * workers + 1).astype(int).tolist()
        path = str(folder / "documents.db")
        jobs = [(path, a, b) for a, b in zip(edges[:-1], edges[1:], strict=True) if a < b]
        vectors = list(pool.map(embed, jobs))
    (folder / "dense").mkdir()
    sizes = np.concatenate([v[0] for v in vectors])
    np.save(folder / "dense/starts.npy", np.concatenate([[0], np.cumsum(sizes)[:-1]]))
    np.save(folder / "dense/vectors.npy", np.vstack([v[1] for v in vectors]))
    del vectors
    say(f"{int(sizes.sum())} passages embedded")
    length = np.array(lengths, dtype=np.float32)
    index = Lexical(join_shelves(folder / "shelves", length), len(length), float(length.mean()))
    index.save(folder / "bm25")
    shutil.rmtree(folder / "shelves")
    say(f"{len(index.documents)} postings written")


def join_shelves(folder: Path, length: np.ndarray) -> dict[str, np.ndarray]:
    """Build the posting lists shelf by shelf. The shelves are in the order of the term ids."""
    kinds = {"doc": np.int32, "word": np.uint64, "times": np.uint16}
    parts, total = [], 0
    for n in range(SHELVES):
        doc, word, times = (np.fromfile(folder / f"{n}.{k}", dtype=t) for k, t in kinds.items())
        part = build(doc, word, times, length)
        part["starts"] = part["starts"][:-1] + total
        total += len(doc)
        parts.append(part)
    parts[-1]["starts"] = np.append(parts[-1]["starts"], total)
    joined = {}
    for name in ("vocabulary", "starts", "documents", "weights"):
        joined[name] = np.concatenate([p.pop(name) for p in parts])
    return joined


def main(out: Path, access: Path, size: int | None, workers: int) -> None:
    begin = time.time()

    def say(what: str) -> None:
        print(f"{time.time() - begin:5.0f} s  {what}", flush=True)

    work = out.with_name(out.name + ".unfinished")
    shutil.rmtree(work, ignore_errors=True)
    file = download(DOCUMENTS)
    keep = sample(size, file) if size else None
    say("documents are here")
    write_index(work, read(file, keep), workers, say)

    permissions, dates = load_access(access, keep)
    permissions.save(work / "permissions")
    dated = dates[(dates["changed"] != "") | (dates["status"] != "")]
    with sqlite3.connect(work / "documents.db") as db:
        db.executemany(
            "UPDATE documents SET changed = ?, status = ? WHERE number = ?",
            zip(dated["changed"], dated["status"], dated.index.tolist(), strict=True),
        )
    db.close()
    shutil.rmtree(out, ignore_errors=True)
    work.rename(out)  # a build that was cut off never looks like a finished one
    say(f"ready in {out}")


def save_access(folder: Path, permissions: Permissions, dates: pd.DataFrame) -> None:
    """Readers and dates of all documents in 1.5 MB, small enough for the repository."""
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "list_of.npz", list_of=permissions.list_of)
    lists = json.dumps(permissions.lists).encode()
    (folder / "lists.json.gz").write_bytes(gzip.compress(lists, mtime=0))
    (folder / "people.json").write_text(json.dumps(permissions.people, indent=1))
    dates[["changed", "status"]].to_parquet(folder / "dates.parquet", compression="zstd")


def load_access(folder: Path, keep: np.ndarray | None) -> tuple[Permissions, pd.DataFrame]:
    list_of = np.load(folder / "list_of.npz")["list_of"]
    dates = pd.read_parquet(folder / "dates.parquet")
    if keep is not None:
        list_of, dates = list_of[keep], dates.iloc[keep].reset_index(drop=True)
    lists = json.loads(gzip.decompress((folder / "lists.json.gz").read_bytes()))
    people = json.loads((folder / "people.json").read_text())
    return Permissions(lists, list_of, people), dates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--documents", type=int, help="build a small index of this many")
    parser.add_argument("--out", type=Path, default=Path("index"))
    parser.add_argument("--access", type=Path, default=Path("access"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.out, args.access, args.documents, args.workers)
