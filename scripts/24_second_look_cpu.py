"""A better second look for people without a GPU. Choose on the practice questions, then test once.

    python scripts/24_second_look_cpu.py score dev      each model reads two passages of 50 documents
    python scripts/24_second_look_cpu.py choose         the best that takes at most 3.5 s for a question
    python scripts/24_second_look_cpu.py score test     only the chosen model and the one in use before
    python scripts/24_second_look_cpu.py test           once

Needs the index and data/candidates.jsonl.gz (`17_second_look.py pack`). It uses the class of the product, so
the time is real too: 4 cores of a server processor from 2023, nothing else running.

Why: most visitors of the demo get no GPU time. For them a model from 2021 read one passage of 50 documents.
The Ettin models came out in May 2026, are as small, and were trained to imitate a much larger one.
"""

import argparse
import json
import time
from importlib import import_module
from pathlib import Path

import numpy as np

from company_assistant.rerank import Reranker, Size

SMALL_8 = "onnx/model_qint8_avx512_vnni.onnx"
FULL = "onnx/model_O3.onnx"
MINILM, ETTIN = "cross-encoder/ms-marco-MiniLM-L6-v2", "cross-encoder/ettin-reranker-{}-v1"
MODELS = {
    "MiniLM, 8 bits": Size(MINILM, SMALL_8, 320, "[PAD]"),
    "MiniLM": Size(MINILM, FULL, 320, "[PAD]"),
    "Ettin 32M, 8 bits": Size(ETTIN.format("32m"), SMALL_8, 400, "[PAD]", head=True),
    "Ettin 32M": Size(ETTIN.format("32m"), FULL, 400, "[PAD]", head=True),
    "Ettin 17M": Size(ETTIN.format("17m"), FULL, 400, "[PAD]", head=True),
}
BEFORE = ("MiniLM, 8 bits", 50, "words", 0.5)
DEPTHS, WEIGHTS = (30, 50), (0.3, 0.5, 0.7, 0.85)
SECONDS = 3.5  # fixed before MiniLM with full weights and Ettin 17M were scored
OUT = Path("results/second_look_cpu.json")
look = import_module("17_second_look")


def read(part: str, name: str = "") -> dict[str, np.ndarray]:
    """The scores by question, and the seconds they took. One file holds all models."""
    path, head = Path(f"results/second_look_cpu_{part}.npz"), f"{name}|" if name else ""
    saved = dict(np.load(path)) if path.exists() else {}
    return {k.removeprefix(head): v for k, v in saved.items() if k.startswith(head)}


def write(part: str, name: str, scores: dict) -> None:
    others = {k: v for k, v in read(part).items() if not k.startswith(f"{name}|")}
    mine = {f"{name}|{k}": v for k, v in scores.items()}
    np.savez_compressed(f"results/second_look_cpu_{part}.npz", **others, **mine)


def questions(part: str) -> list[dict]:
    """With the ones that nobody may answer. They count as not found, as in script 17."""
    rows = look.lines(look.CANDIDATES)
    return [r for r in rows if (r["part"] == "dev") == (part == "dev") and r["gold"]]


def score(part: str, names: dict[str, int]) -> None:
    library = import_module("10_reading").Benchmark().library
    may = library.permissions.may_read
    rows = [r for r in questions(part) if any(may(r["person"], g) for g in r["gold"])]
    for name, depth in names.items():
        done = read(part, name)
        spent, count, model = float(done.pop("seconds", 0)), 0, Reranker(MODELS[name])
        for r in (r for r in rows if r["question_id"] not in done):
            texts = [library._row(n)[2:4] for n in r["numbers"][:depth]]
            pairs = [
                f"{title[:200]}\n{text[start[which] : start[which] + look.LONG]}"
                for which in (0, 1)
                for (title, text), start in zip(texts, r["starts"], strict=False)
            ]
            begin = time.perf_counter()
            got = model.scores(r["question"], pairs)
            spent += time.perf_counter() - begin
            done[r["question_id"]] = got.reshape(2, -1).T
            count += 1
            if count % 20 == 0:
                write(part, name, done | {"seconds": spent})
                print(part, name, len(done), "of", len(rows), flush=True)
        write(part, name, done | {"seconds": spent})
        print(part, name, round(1000 * spent / sum(map(np.size, done.values())), 1), "ms a passage")


def measure(part: str, way: tuple) -> dict[int, np.ndarray]:
    name, depth, passages, weight = way
    scores, at = read(part, name), {k: [] for k in look.LOOK}
    for r in questions(part):
        if r["question_id"] in scores:
            order, _ = look.ranked(r, scores[r["question_id"]], depth, passages, weight)
        for k in look.LOOK:
            at[k].append(look.recall(r, order, k) if r["question_id"] in scores else 0.0)
    return {k: np.array(v) for k, v in at.items()}


def seconds(part: str, way: tuple) -> float:
    scores = read(part, way[0])
    each = float(scores.pop("seconds")) / sum(map(np.size, scores.values()))
    return round(each * way[1] * (2 if way[2] == "best of both" else 1), 1)


def first(part: str) -> list[float]:
    rows = questions(part)
    found = [[look.recall(r, np.arange(k), k) for r in rows] for k in look.LOOK]
    return [round(float(np.mean(x)), 4) for x in found]


def choose() -> None:
    scored = [n for n in MODELS if read("dev", n)]
    ways = [
        (n, d, p, w) for n in scored
        for d in DEPTHS for p in ("words", "best of both") for w in WEIGHTS
    ]  # fmt: skip
    tried = [
        [*w, seconds("dev", w), [round(float(x.mean()), 4) for x in measure("dev", w).values()]]
        for w in ways
    ]
    best = max((t for t in tried if t[4] <= SECONDS), key=lambda t: sum(t[5]))
    each = {n: max((t for t in tried if t[0] == n), key=lambda t: sum(t[5])) for n in scored}
    out = {
        "practice questions": len(questions("dev")), "recall at": look.LOOK,
        "first search only": first("dev"), "before": next(t for t in tried if tuple(t[:4]) == BEFORE),
        "chosen": best, "best of each model, however slow": each, "all": tried,
    }  # fmt: skip
    OUT.write_text(json.dumps(out, indent=0))
    for name in ("first search only", "before", "chosen"):
        print(f"{name:20s}", out[name])
    for t in each.values():
        print("best of", t)


def test() -> None:
    out = json.loads(OUT.read_text())
    ways = {"before": BEFORE, "chosen": tuple(out["chosen"][:4])}
    got = {n: measure("test", w) for n, w in ways.items()}
    draw = np.random.default_rng(0)
    result = {"questions": len(questions("test")), "first search only": first("test")}
    for k in look.LOOK:
        old, new = got["before"][k], got["chosen"][k]
        gain = new - old
        pick = draw.integers(0, len(gain), (5000, len(gain)))
        result[f"top {k}"] = {
            "before": round(float(old.mean()), 4), "now": round(float(new.mean()), 4),
            "range of the gain": np.percentile(gain[pick].mean(1), [2.5, 97.5]).round(4).tolist(),
            "better": int((gain > 0).sum()), "worse": int((gain < 0).sum()),
        }  # fmt: skip
    result["seconds"] = {n: seconds("test", w) for n, w in ways.items()}
    OUT.write_text(json.dumps(out | {"test": result}, indent=0))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("score", "choose", "test"))
    parser.add_argument("part", nargs="?", choices=("dev", "test"), default="dev")
    a = parser.parse_args()
    if a.step == "score":
        names = dict.fromkeys(MODELS, max(DEPTHS))
        if a.part == "test":
            chosen = json.loads(OUT.read_text())["chosen"]
            names = {chosen[0]: chosen[1], BEFORE[0]: BEFORE[1]}
        score(a.part, names)
    else:
        {"choose": choose, "test": test}[a.step]()
