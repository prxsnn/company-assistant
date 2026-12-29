"""Do changes count at once, on all 511,962 documents, while people search, and after a crash?

    python scripts/14_live_changes.py [folder for a copy of the database]

Starts the real service on a copy of the database and talks to it over HTTP. The index is not changed.

1. Take access away from a document that the person has just found, and search again. Then give it back.
2. Edit a document: only the new version may be found, and by its new words.
3. Delete it: gone from the search, and its text gone from the file on disk.
4. The same while 8 people search without a break. A search that began after the change was confirmed
   must not show the document.
5. Kill the server in the middle of writing, start it again: every confirmed change must still count.
6. How much slower does the search get with many changes that wait for the next rebuild?
"""

import json
import os
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np

from company_assistant import questions
from company_assistant.library import Library
from company_assistant.service import Tokens

URL, SECRET, ADMIN = "http://127.0.0.1:8011", secrets.token_hex(16), secrets.token_hex(16)
folder = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/live-changes")
tokens, rng, out = Tokens(SECRET), np.random.default_rng(42), {}


def start() -> tuple[subprocess.Popen, float]:
    env = {
        **os.environ, "INDEX": str(folder), "TOKEN_SECRET": SECRET, "ADMIN_KEY": ADMIN,
        "SECOND_LOOK": "off", "AUDIT_LOG": str(folder / "audit.jsonl"),
    }  # fmt: skip
    command = (
        "uvicorn company_assistant.app:from_environment --factory --log-level error --port 8011"
    )
    begin = time.perf_counter()
    server = subprocess.Popen([sys.executable, "-m", *command.split()], env=env)
    while server.poll() is None:
        try:
            httpx.get(f"{URL}/health").raise_for_status()
            return server, time.perf_counter() - begin
        except httpx.HTTPError:
            time.sleep(0.2)
    raise RuntimeError("the server did not start")


client = httpx.Client(base_url=URL, timeout=120)


def find(person: str, question: str, web: httpx.Client = client) -> list[dict]:
    head = {"authorization": f"Bearer {tokens.sign(person)}"}
    reply = web.get("/search", params={"q": question[:2000]}, headers=head)
    reply.raise_for_status()
    return reply.json()["results"]


def ids(rows: list[dict]) -> list[str]:
    return [r["id"] for r in rows]


def change(method: str, path: str, body: dict | None = None) -> float:
    begin = time.perf_counter()
    reply = client.request(method, path, json=body, headers={"x-admin-key": ADMIN})
    reply.raise_for_status()
    return time.perf_counter() - begin


def edit(case: dict, text: str) -> float:
    body = {"source": case["source"], "title": case["title"], "text": text, "changed": "2026-12-27"}
    return change("PUT", f"/documents/{case['id']}", {**body, "readers": [f"@{case['person']}"]})


def ms(values: list[float]) -> dict:
    p50, p95 = np.percentile(values, [50, 95]) * 1000
    return {"p50 ms": round(float(p50), 1), "p95 ms": round(float(p95), 1), "changes": len(values)}


def cases_from(library: Library, wanted: int) -> list[dict]:
    """A question, somebody who may read the document that answers it, and that document."""
    ids_ = [i for (i,) in library.db.execute("SELECT id FROM documents ORDER BY number")]
    table = questions.load(ids_)
    people, seen, cases = sorted(library.permissions.people), set(), []
    for q in table[table["gold"].map(bool)].sample(frac=1, random_state=42).itertuples():
        number = int(q.gold[0])
        may = [p for p in people if library.permissions.may_read(p, number)]
        if ids_[number] in seen or not may:
            continue
        person = str(rng.choice(may))
        if number not in [h.number for h in library.search(person, q.question).hits]:
            continue
        seen.add(ids_[number])
        _, source, title, text, _, _ = library._row(number)
        cases.append({"id": ids_[number], "person": person, "question": q.question,
                      "source": source, "title": title, "text": text})  # fmt: skip
        if len(cases) == wanted:
            break
    return cases


def on_disk(text: str) -> bool:
    """Is this piece of text still anywhere in the database files?"""
    piece = text.encode()
    return any(
        subprocess.run(["grep", "-qaF", "-f", "-", str(f)], input=piece).returncode == 0
        for f in folder.glob("documents.db*")
    )


# A copy, because the test writes
shutil.rmtree(folder, ignore_errors=True)
folder.mkdir(parents=True)
for part in ("bm25", "dense", "permissions"):
    (folder / part).symlink_to(Path("index", part).resolve())
shutil.copy("index/documents.db", folder / "documents.db")
library = Library.load(folder)
cases = cases_from(library, 240)
library.db.close()
del library
print(len(cases), "documents that their person finds", flush=True)
server, seconds = start()
out["start, seconds"] = round(seconds, 1)

# 1. Access
taken, back, still, missing = [], [], 0, 0
for c in cases[:100]:
    assert c["id"] in ids(find(c["person"], c["question"]))
    taken.append(change("PUT", f"/documents/{c['id']}/readers", {"readers": []}))
    still += c["id"] in ids(find(c["person"], c["question"]))
    back.append(change("PUT", f"/documents/{c['id']}/readers", {"readers": [f"@{c['person']}"]}))
    missing += c["id"] not in ids(find(c["person"], c["question"]))
out["access taken away"] = {**ms(taken), "still shown in the next search": still}
out["access given back"] = {**ms(back), "not found in the next search": missing}
print(out, flush=True)

# 2. Edits
times, new_found, copies, old_date = [], 0, 0, 0
for n, c in enumerate(cases[:100]):
    word = f"zephyrium{n}x"
    times.append(edit(c, f"{c['text']}\nThe new code word is {word}."))
    rows = find(c["person"], f"code word {word}")
    new_found += c["id"] in ids(rows)
    rows = [r for r in find(c["person"], c["question"]) if r["id"] == c["id"]]
    copies += len(rows) > 1
    old_date += any(r["changed"] != "2026-12-27" for r in rows)
out["edited"] = {
    **ms(times),
    "found by its new word": new_found,
    "old version also shown": copies + old_date,
}
print(out["edited"], flush=True)

# 3. Deletes
times, still, left = [], 0, 0
for c in cases[:100]:
    times.append(change("DELETE", f"/documents/{c['id']}"))
    still += c["id"] in ids(find(c["person"], c["question"]))
pieces = [max(c["text"].splitlines(), key=len)[:200] for c in cases[:100]]
db = sqlite3.connect(folder / "documents.db")
elsewhere = (
    "SELECT count(*) FROM documents WHERE instr(text, ?)"  # another document may say the same
)
before = [on_disk(p) and not db.execute(elsewhere, (p,)).fetchone()[0] for p in pieces]
db.close()
out["deleted"] = {
    **ms(times), "still shown in the next search": still,
    "text still in the database file": f"{sum(before)} of {len(before)}",
}  # fmt: skip
print(out["deleted"], flush=True)

# 4. Changes while others search
log, confirmed, stop = [], {}, threading.Event()


def searcher(seed: int) -> None:
    mine = np.random.default_rng(seed)
    with httpx.Client(base_url=URL, timeout=120) as web:
        while not stop.is_set():
            c = cases[100 + int(mine.integers(100))]
            begin = time.perf_counter()
            shown = c["id"] in ids(find(c["person"], c["question"], web))
            log.append((c["id"], begin, time.perf_counter(), shown))


threads = [threading.Thread(target=searcher, args=(i,)) for i in range(8)]
for t in threads:
    t.start()
times = []
for c in cases[100:200]:
    times.append(change("PUT", f"/documents/{c['id']}/readers", {"readers": []}))
    confirmed[c["id"]] = time.perf_counter()
    time.sleep(0.1)
time.sleep(3)
stop.set()
for t in threads:
    t.join()
after = [shown for i, begin, _, shown in log if begin > confirmed[i]]
during = [shown for i, begin, end, shown in log if begin <= confirmed[i] < end]
out["access taken away while 8 people search"] = {
    **ms(times), "searches": len(log),
    "began after the change": len(after), "of those, showed the document": sum(after),
    "were running during the change": len(during), "of those, showed the document ": sum(during),
}  # fmt: skip
print(out["access taken away while 8 people search"], flush=True)

# 5. A crash while writing
done, broken = [], threading.Event()


def writer() -> None:
    for c in cases[200:240] * 50:
        kind = len(done) % 3
        try:
            if kind == 0:
                edit(c, f"{c['text']}\nVersion number{len(done)}q.")
            elif kind == 1:
                change("PUT", f"/documents/{c['id']}/readers", {"readers": []})
            else:
                edit(c, f"{c['text']}\nVersion number{len(done)}q.")
        except httpx.HTTPError:
            broken.set()
            return
        done.append((c, kind, f"number{len(done)}q"))


thread = threading.Thread(target=writer)
thread.start()
time.sleep(3)
server.send_signal(signal.SIGKILL)
server.wait()
thread.join()
client = httpx.Client(base_url=URL, timeout=120)
server, seconds = start()
last = {c["id"]: (c, kind, word) for c, kind, word in done}
unsure = cases[200:240][len(done) % 40]["id"]  # the one that was being written
last.pop(unsure, None)
lost = 0
for c, kind, word in last.values():
    rows = ids(find(c["person"], f"version {word}"))
    lost += (c["id"] in rows) if kind == 1 else (not rows or rows[0] != c["id"])
old = sum(c["id"] in ids(find(c["person"], c["question"])) for c in cases[:200])
out["killed while writing, started again"] = {
    "start, seconds": round(seconds, 1), "confirmed changes before": len(done),
    "documents checked": len(last), "changes lost": lost,
    "earlier removed or closed documents checked": 200, "shown again": old,
}  # fmt: skip
print(out["killed while writing, started again"], flush=True)

# 6. Many waiting changes
speed, count = {}, 0
asked = [cases[200 + i % 40] for i in range(60)]
for goal in (0, 1000, 5000):
    while count < goal:
        c = cases[count % 240]
        body = {
            "source": c["source"],
            "title": c["title"],
            "text": c["text"],
            "readers": [f"@{c['person']}"],
        }
        change("PUT", f"/documents/new-{count}", body)
        count += 1
    took = []
    for c in asked:
        begin = time.perf_counter()
        find(c["person"], c["question"])
        took.append(time.perf_counter() - begin)
    waiting = goal + len(done)
    speed[f"{goal} new documents"] = {k: v for k, v in ms(took).items() if k != "changes"}
    print(waiting, speed, flush=True)
out["search time with new documents waiting for a rebuild"] = speed
server.terminate()
server.wait()
Path("results/live_changes.json").write_text(json.dumps(out, indent=1))
shutil.rmtree(folder)
