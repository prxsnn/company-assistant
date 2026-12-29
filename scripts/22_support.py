"""Does the source that a sentence names really say so? Checks each cited sentence of the saved answers.

python scripts/22_support.py        needs data/readings.jsonl.gz, PyTorch and about 25 minutes on a CPU

The assistant itself checks only numbers, names and addresses in code. This is the slower check behind it,
for the evaluation: MiniCheck (Tang et al., EMNLP 2024, https://arxiv.org/abs/2404.10774), a small model
trained for one question, does this text support this sentence. It is a third model from a third maker, and
it never sees the right answer. So "supported" does not mean "right".

A checker has to pass an exam first. So it also gets sentences whose truth is known:
copied: a sentence taken from the source itself. Should be supported.
own fact: a fact that the benchmark lists for a right answer, next to its document. Should be supported, and it
is in other words than the document.
other source: the sentence of an answer next to the sources of another question. Should not be.
changed number: one number of a sentence is changed. Should not be.
"""

import json
import random
import re
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np

from company_assistant.answer import _CITE, Source, check
from company_assistant.text import terms

MODEL = "lytang/MiniCheck-RoBERTa-Large"
CHUNK, LIMIT = 1500, 0.5  # characters of a source at once, and the usual limit of the model
OUT = Path("results/support.json")


def cited_sentences(model: str, path: Path) -> list[dict]:
    same = import_module("20_same_case")
    grades = import_module("15_answer_report").read_grades("gemma4-judge")
    out = []
    for key, who, a, row in same.answers(model, path):
        if who != "with_access":
            continue
        sources = [
            Source(h["number"], h["title"], h["source"], h["changed"], text)
            for h, text in zip(row["found"], row["after"], strict=True)
            if text
        ]
        answer = check(a["reply"], a["question"], sources)
        for claim in answer.claims:
            named = [sources[c - 1] for c in dict.fromkeys(claim.cites) if 1 <= c <= len(sources)]
            text = _CITE.sub("", claim.text).replace("**", "").strip(" -*")
            if named and len(re.findall(r"[a-z]{3,}", text)) >= 3:  # not a heading or a list number
                right = grades.get(key, {}).get("aligned") == "yes"
                out.append({"answer": key, "right": right, "text": text, "sources": named})
    return out


def parts(source: Source) -> list[str]:
    head = f"{source.title}{f' ({source.changed})' if source.changed else ''}\n"
    step = CHUNK - 300  # overlapping, so that a sentence on an edge is whole in one of them
    return [
        head + source.text[i : i + CHUNK] for i in range(0, max(len(source.text) - 300, 1), step)
    ]


def collected(claim: str, sources: list[Source]) -> str:
    """The lines of all named sources that share the most, and the rarest, words with the sentence.

    A sentence often joins facts from two places or two sources. No single stretch of text holds them all.
    """
    lines = [(s, x) for s in sources for x in re.split(r"(?<=[.!?])\s+|\n", s.text) if x.strip()]
    words = [set(terms(x)) for _, x in lines]
    often = Counter(t for w in words for t in w)
    asked = set(terms(claim))
    value = [sum(1 / often[t] for t in w & asked) for w in words]
    keep, room = set(), CHUNK
    for j in sorted(range(len(lines)), key=lambda j: -value[j]):
        if value[j] > 0 and len(lines[j][1]) < room:
            keep.add(j)
            room -= len(lines[j][1])
    out, last = [], None
    for j in sorted(keep):
        source, line = lines[j]
        if source is not last:
            out.append(f"{source.title}{f' ({source.changed})' if source.changed else ''}")
        out.append(line)
        last = source
    return "\n".join(out)


def own_facts(count: int = 60) -> list[dict]:
    """One fact for each practice question that needs a single document."""
    b, out = import_module("10_reading").Benchmark(), []
    for i in b.part("dev"):
        q = b.table.loc[i]
        if len(q.gold) == 1 and len(q.answer_facts) and len(out) < count:
            _, kind, title, text, changed, _ = b.library._row(int(q.gold[0]))
            source = Source(int(q.gold[0]), title, kind, changed, text)
            out.append({"answer": i, "text": q.answer_facts[0], "sources": [source]})
    return out


def exam(claims: list[dict]) -> dict[str, list[dict]]:
    rng = random.Random(42)
    some = rng.sample(claims, 60)
    copied, changed = [], []
    for c in some:
        lines = re.split(r"(?<=[.!?])\s+|\n", c["sources"][0].text)
        lines = [x.strip() for x in lines if 50 < len(x.strip()) < 250]
        if lines:
            copied.append({**c, "text": rng.choice(lines)})
    for c in claims:
        number = re.search(r"\b[2-9]\d?\b", c["text"])
        if number and len(changed) < 60:
            new = str(int(number[0]) * 2 + 3)
            changed.append(
                {**c, "text": c["text"][: number.start()] + new + c["text"][number.end() :]}
            )
    other = [{**c, "sources": some[(k + 7) % len(some)]["sources"]} for k, c in enumerate(some)]
    return {
        "copied": copied,
        "own fact": own_facts(),
        "other source": other,
        "changed number": changed,
    }


class Checker:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL, dtype=torch.bfloat16)
        self.model.eval()

    def best(self, claims: list[dict]) -> list[float]:
        """How sure the model is, for the part of the named sources that supports the sentence best."""
        pairs = [
            (k, p, c["text"])
            for k, c in enumerate(claims)
            for p in [
                collected(c["text"], c["sources"]),
                *(p for s in c["sources"] for p in parts(s)),
            ]
        ]
        order, best = (
            sorted(range(len(pairs)), key=lambda j: len(pairs[j][1])),
            np.zeros(len(claims)),
        )
        for i in range(0, len(order), 16):
            some = [pairs[j] for j in order[i : i + 16]]
            ready = self.tokenizer(
                [p for _, p, _ in some], [t for _, _, t in some], truncation="only_first",
                max_length=512, padding=True, return_tensors="pt",
            )  # fmt: skip
            with self.torch.inference_mode():
                sure = self.model(**ready).logits.float().softmax(-1)[:, 1].tolist()
            for (k, _, _), value in zip(some, sure, strict=True):
                best[k] = max(best[k], value)
            if i % 320 == 0:
                print(i, "of", len(order), flush=True)
        return best.round(4).tolist()


def share(values: list[bool]) -> dict:
    return {"n": len(values), "yes": sum(values), "share": round(100 * float(np.mean(values)), 1)}


def main() -> None:
    same = import_module("20_same_case")
    claims, checker = cited_sentences(same.PRACTICE, same.OLD), Checker()
    out = {"model": MODEL, "exam": {}}
    for name, known in exam(claims).items():
        out["exam"][name] = share([v > LIMIT for v in checker.best(known)])
        print(name, out["exam"][name], flush=True)
    sure = checker.best(claims)
    good = [v > LIMIT for v in sure]
    answers: dict[str, list[bool]] = {}
    for c, g in zip(claims, good, strict=True):
        answers.setdefault(c["answer"], []).append(g)
    right = {c["answer"]: c["right"] for c in claims}
    out |= {
        "cited sentences that the source supports": share(good),
        "in right answers": share([g for c, g in zip(claims, good, strict=True) if c["right"]]),
        "in other answers": share([g for c, g in zip(claims, good, strict=True) if not c["right"]]),
        "answers with every sentence supported": share([all(v) for v in answers.values()]),
        "right answers with every sentence supported": share(
            [all(v) for k, v in answers.items() if right[k]]
        ),
        "other answers with every sentence supported": share(
            [all(v) for k, v in answers.items() if not right[k]]
        ),
        "each": [[c["answer"], v] for c, v in zip(claims, sure, strict=True)],
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "each"}, indent=1))


if __name__ == "__main__":
    main()
