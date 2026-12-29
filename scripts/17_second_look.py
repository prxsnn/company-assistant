"""Find a better second look at the found documents. Choose on the practice questions, then test once.

    python scripts/17_second_look.py pack       here: the 200 best documents for each question, without texts
    python scripts/17_second_look.py score dev  on a GPU: every model reads every candidate
    python scripts/17_second_look.py choose     the best model, depth and weight on the practice questions
    python scripts/17_second_look.py score test only the chosen model. The one in use was tested by script 02
    python scripts/17_second_look.py read       what the language model would now get, for scripts/11_answer_test.py

Why: in 47 of 76 wrong answers a needed document was not among the 8 that the model reads. But the first
search holds 92% of the needed documents among its 500. So the order is the problem, not the finding.
The second look also read just one passage of each document, chosen by the words of the question. If the
document says it in other words, that is the wrong passage. Now it can also read the passage that is
nearest in meaning.
"""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

CANDIDATES, READINGS = Path("data/candidates.jsonl.gz"), Path("data/readings.jsonl.gz")
NEW_READINGS = Path("data/readings_second_look.jsonl.gz")
CHOICE = Path("results/second_look_new.json")
MODELS = {  # name -> (model, passages at once)
    "now": ("Alibaba-NLP/gte-reranker-modernbert-base", 64),
    "bge": ("BAAI/bge-reranker-v2-m3", 64),
    "qwen": ("Qwen/Qwen3-Reranker-0.6B", 48),
}
# Qwen takes 18 s for a question on a T4, four times as long as the model in use. Too slow for a live page.
DEFAULT = ("now", "bge")
DEEP, LONG = 200, 1200
DEPTHS, WEIGHTS = (50, 100, 200), (0.3, 0.5, 0.7, 0.85)
PASSAGES = {
    "words": lambda s: s[:, 0],
    "meaning": lambda s: s[:, 1],
    "best of both": lambda s: s.max(1),
    "both": lambda s: s.mean(1),
}
IN_USE = ("now", 50, "words", 0.5)  # the setting of the online version
LOOK = (5, 8, 10)  # chosen by the mean of these, because one of them alone jumps about by chance


def lines(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as file:
        return [json.loads(line) for line in file]


def pack() -> None:
    from importlib import import_module

    from company_assistant.dense import PASSAGE, STEP
    from company_assistant.lexical import top
    from company_assistant.library import EXTRA, FOUND, MEANING, spread
    from company_assistant.rerank import best_passage
    from company_assistant.text import terms

    r = import_module("10_reading")
    b = r.Benchmark()
    library, dense = b.library, b.library.dense
    people = json.loads(r.PEOPLE.read_text())
    extra = json.loads(Path("results/extra_terms.json").read_text())
    fresh = {(q["question_id"]) for q in lines(READINGS) if q["who"] == "with_access"}
    count = 0
    with gzip.open(CANDIDATES, "wt") as file:
        for i, q in b.table.iterrows():
            person = people[i]["with_access"]
            if not person or not (q.gold or i in fresh):
                continue
            allowed = library.permissions.allowed(person) & library.alive
            view = library.lexical.seen_by(allowed)
            words = library._keyword(q.question, [], view)
            if extra.get(i):
                words += EXTRA * library._keyword(" ".join(extra[i]), [], view)
            found = top(words, FOUND, allowed)
            near = spread(library._meaning(q.question, found, []))
            score = (1 - MEANING) * words[found] / words[found].max() + MEANING * near
            order = np.argsort(-score, kind="stable")[:DEEP]
            asked, starts, about, sources = dense.encode([q.question])[0], [], [], []
            for n in found[order]:
                row = library._row(int(n))
                by_words = row[3].find(best_passage(view, q.question, row[3]))
                part = slice(dense.starts[n], dense.starts[n + 1])
                nearest = int(np.argmax(dense.vectors[part].astype(np.float32) @ asked)) * STEP
                starts.append([by_words, nearest])
                about.append([row[0], row[4], row[5]])
                sources.append(row[1])
            assert PASSAGE == LONG
            line = {
                "question_id": i, "part": q.part, "type": q.question_type, "person": person,
                "question": q.question, "gold": sorted(set(map(int, q.gold))), "fresh": i in fresh,
                "readable": int(allowed.sum()), "numbers": found[order].tolist(),
                "score": score[order].round(5).tolist(), "starts": starts,
                "about": about if i in fresh else [], "sources": sources if i in fresh else [],
                "rarity": {str(t): round(float(view.rarity(t)), 5) for t in terms(q.question)},
            }  # fmt: skip
            file.write(json.dumps(line) + "\n")
            count += 1
            if count % 50 == 0:
                print(count, flush=True)
    print(count, "questions,", CANDIDATES.stat().st_size // 1024, "KB")


def documents(rows: list[dict], file: str) -> dict[int, tuple[str, str]]:
    """Title and text of the candidates, from the benchmark's own file. A number is a row of it."""
    import pyarrow.parquet as pq

    from company_assistant.text import clean

    wanted, out, first = {n for r in rows for n in r["numbers"]}, {}, 0
    for batch in pq.ParquetFile(file).iter_batches(
        20_000, columns=["source_type", "title", "content"]
    ):
        columns = [batch.column(c) for c in range(3)]
        for k in range(batch.num_rows):
            if first + k in wanted:
                source, title, text = (c[k].as_py() for c in columns)
                out[first + k] = (title or "", clean(source, text))
        first += batch.num_rows
    return out


class CrossEncoder:
    """Reads question and passage together, and gives one number."""

    def __init__(self, name: str, device: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        kind = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(name, dtype=kind)
        self.model.to(device).eval()

    def batch(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        ready = self.tokenizer(
            [q for q, _ in pairs], [p for _, p in pairs], truncation="only_second", padding=True,
            max_length=400, return_tensors="pt",
        ).to(self.device)  # fmt: skip
        with self.torch.inference_mode():
            return self.model(**ready).logits.float().cpu().numpy().reshape(-1)


class YesOrNo:
    """A small language model that is asked whether the passage answers the question.

    The score is how much more likely "yes" is than "no" as its next word.
    """

    BEFORE = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
        'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
    )
    AFTER = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    TASK = "Given a question of an employee, find the internal company document that answers it"

    def __init__(self, name: str, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        kind = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=kind).to(device).eval()
        self.yes, self.no = (self.tokenizer.convert_tokens_to_ids(w) for w in ("yes", "no"))
        self.head = self.tokenizer.encode(self.BEFORE, add_special_tokens=False)
        self.tail = self.tokenizer.encode(self.AFTER, add_special_tokens=False)

    def batch(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        texts = [f"<Instruct>: {self.TASK}\n<Query>: {q}\n<Document>: {p}" for q, p in pairs]
        middle = self.tokenizer(texts, truncation=True, max_length=420, add_special_tokens=False)
        ids = [self.head + m + self.tail for m in middle["input_ids"]]
        ready = self.tokenizer.pad({"input_ids": ids}, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            last = self.model(**ready, logits_to_keep=1).logits[:, -1].float()
        return (last[:, self.yes] - last[:, self.no]).cpu().numpy()


def score(part: str, file: str, names: list[str], device: str, first: int) -> None:
    rows = [r for r in lines(CANDIDATES) if (r["part"] == "dev") == (part == "dev")][:first]
    texts: dict[int, tuple[str, str]] = {}
    for name in names:
        out = Path(f"results/second_look_new_{part}_{name}.npz")
        scores = dict(np.load(out)) if out.exists() else {}  # goes on where a stopped run was
        todo = [r for r in rows if r["question_id"] not in scores]
        if not todo:
            print(f"{part} {name}: already complete", flush=True)
            continue
        texts = texts or documents(rows, file)
        model, size = MODELS[name]
        model = (YesOrNo if name == "qwen" else CrossEncoder)(model, device)
        begin = time.time()
        for k, r in enumerate(todo, 1):
            pairs = []
            for n, starts in zip(r["numbers"], r["starts"], strict=True):
                title, text = texts[n]
                pairs += [(r["question"], f"{title[:200]}\n{text[s : s + LONG]}") for s in starts]
            # Passages of similar length share a batch, so that little work goes into padding.
            order, got = np.argsort([len(p) for _, p in pairs]), np.zeros(len(pairs), np.float32)
            for a in range(0, len(order), size):
                some = order[a : a + size]
                got[some] = model.batch([pairs[j] for j in some])
            scores[r["question_id"]] = got.reshape(-1, 2)
            if k % 20 == 0 or k == len(todo):
                part_done = out.with_name("unfinished.npz")
                np.savez_compressed(part_done, **scores)
                part_done.replace(out)  # in one step, so that the file is never half written
                each = (time.time() - begin) / k
                left = each * (len(todo) - k) / 60
                print(
                    f"{part} {name}: {len(scores)}/{len(rows)}, {each:.1f} s each, {left:.0f} min left",
                    flush=True,
                )
        del model


def spread(values: np.ndarray) -> np.ndarray:
    low, high = values.min(), values.max()
    return (values - low) / (high - low) if high > low else np.zeros_like(values)


def ranked(r: dict, scores: np.ndarray, depth: int, passages: str, weight: float):
    """The new order of the first `depth` documents of a question, and their scores."""
    again = spread(PASSAGES[passages](scores[:depth]))
    mixed = (1 - weight) * spread(np.array(r["score"][:depth])) + weight * again
    order = np.argsort(-mixed, kind="stable")
    return order, mixed[order]


def recall(r: dict, order: np.ndarray, k: int) -> float:
    return len({r["numbers"][j] for j in order[:k]} & set(r["gold"])) / len(r["gold"])


def table(part: str) -> tuple[list[dict], dict[str, dict]]:
    rows = [r for r in lines(CANDIDATES) if (r["part"] == "dev") == (part == "dev") and r["gold"]]
    files = {n: Path(f"results/second_look_new_{part}_{n}.npz") for n in MODELS}
    scores = {n: dict(np.load(f)) for n, f in files.items() if f.exists()}
    scores = {n: s for n, s in scores.items() if all(r["question_id"] in s for r in rows)}
    return [r for r in rows if all(r["question_id"] in s for s in scores.values())], scores


def choose() -> None:
    rows, scores = table("dev")
    tried = {}
    for name, passages, depth, weight in (
        (n, p, d, w) for n in scores for p in PASSAGES for d in DEPTHS for w in WEIGHTS
    ):
        at = {k: [] for k in LOOK}
        for r in rows:
            order, _ = ranked(r, scores[name][r["question_id"]], depth, passages, weight)
            for k in LOOK:
                at[k].append(recall(r, order, k))
        tried[name, depth, passages, weight] = [round(float(np.mean(v)), 4) for v in at.values()]
    best = max(tried, key=lambda t: (sum(tried[t]), -t[1]))
    out = {
        "practice questions": len(rows), "recall at": LOOK,
        "in use": [*IN_USE, tried[IN_USE]], "chosen": [*best, tried[best]],
        "best of each model": {
            n: max(([*t, v] for t, v in tried.items() if t[0] == n), key=lambda x: sum(x[-1]))
            for n in scores
        },
        "all": [[*t, v] for t, v in tried.items()],
    }  # fmt: skip
    CHOICE.write_text(json.dumps(out, indent=0))
    print("in use ", out["in use"])
    for x in out["best of each model"].values():
        print("best of", x)
    print("chosen ", out["chosen"])


def read(file: str) -> None:
    """Test the chosen way once, and write what the language model gets from it."""
    from company_assistant.assistant import READ, ROOM
    from company_assistant.reading import share_room

    class Rarity:
        def __init__(self, known: dict[str, float]):
            self.known = known

        def rarity(self, term: int) -> float:
            return self.known[str(term)]

    choice = json.loads(CHOICE.read_text())
    ways = {"in use": choice["in use"][:4], "chosen": choice["chosen"][:4]}
    rows, scores = table("test")
    result = {}
    for way, (name, depth, passages, weight) in ways.items():
        if name not in scores:
            continue
        each = {k: [] for k in LOOK}
        for r in rows:
            order, _ = ranked(r, scores[name][r["question_id"]], depth, passages, weight)
            for k in LOOK:
                each[k].append(round(recall(r, order, k), 4))
        result[way] = each
        print(f"test, {way}:", len(rows), {k: round(float(np.mean(v)), 4) for k, v in each.items()})
    choice["test"] = result
    CHOICE.write_text(json.dumps(choice, indent=0))

    old = {q["question_id"]: q for q in lines(READINGS) if q["who"] == "with_access"}
    fresh = {r["question_id"]: r for r in lines(CANDIDATES) if r["fresh"]}
    texts = documents(list(fresh.values()), file)
    name, depth, passages, weight = ways["chosen"]
    same = 0
    with gzip.open(NEW_READINGS, "wt") as out:
        for i, before in old.items():
            r = fresh[i]
            order, value = ranked(r, scores[name][i], depth, passages, weight)
            found = []
            for j, v in zip(order[:READ], value, strict=False):
                n = r["numbers"][j]
                id_, changed, status = r["about"][j]
                found.append({
                    "number": n, "id": id_, "source": r["sources"][j], "title": texts[n][0],
                    "changed": changed, "status": status, "score": round(float(v), 4),
                })  # fmt: skip
            shown = share_room(
                Rarity(r["rarity"]), r["question"],
                [(h["score"], texts[h["number"]][1]) for h in found], ROOM,
            )  # fmt: skip
            same += {h["number"] for h in found} == {h["number"] for h in before["found"]}
            line = {**before, "found": found, "before": before["after"], "after": shown}
            out.write(json.dumps(line) + "\n")
    print(len(old), "readings,", same, "of them with the same 8 documents as before")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("pack", "score", "choose", "read"))
    parser.add_argument("part", nargs="?", choices=("dev", "test"), default="dev")
    parser.add_argument("--file", default="data/erag/data/documents/test.parquet")
    parser.add_argument("--models", nargs="+", choices=list(MODELS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--first", type=int, default=10_000)
    a = parser.parse_args()
    if a.step == "pack":
        pack()
    elif a.step == "choose":
        choose()
    elif a.step == "read":
        read(a.file)
    else:
        names = a.models or list(DEFAULT)
        if a.part == "test":
            names = [json.loads(CHOICE.read_text())["chosen"][0]]
        score(a.part, a.file, names, a.device, a.first)
