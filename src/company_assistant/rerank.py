"""Second look: read the question and the best passage of each candidate together.

Two sizes. The small model reads 100 passages in about 3 seconds on 4 CPU cores. The large one finds more
and reads 400, on a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import erf, sqrt

import numpy as np

from .lexical import Lexical, View
from .text import terms

PASSAGE, STEP = 1200, 600


@dataclass(frozen=True)
class Look:
    """How much a second look reads, and how much it counts. Chosen on the practice questions."""

    documents: int
    nearest: bool  # also read the passage that is nearest in meaning, not only the one by words
    share: float


ONCE = Look(50, False, 0.5)  # the first version, and the large model on a processor
QUICK = Look(50, True, 0.7)  # for a processor
DEEP = Look(200, True, 0.85)  # for a GPU, eight times as much to read


class NoGpu(Exception):
    """The shared GPU is not free. The search then uses `instead`."""


@dataclass(frozen=True)
class Size:
    name: str
    file: str
    tokens: int
    pad: str
    head: bool = False  # the file ends before the last layers, which are stored next to it
    look: Look = QUICK


# With 8-bit weights the Ettin models are no faster and find less (decision 46).
SMALL = Size("cross-encoder/ettin-reranker-17m-v1", "onnx/model_O3.onnx", 400, "[PAD]", head=True)
LARGE = Size(
    "Alibaba-NLP/gte-reranker-modernbert-base", "onnx/model_int8.onnx", 400, "[PAD]", look=ONCE
)

# The large model as it was published, 300 MB. The order survives 8 bits, the number itself does not (decision 47).
FULL = replace(LARGE, file="onnx/model_fp16.onnx")


def best_passage(index: Lexical | View, query: str, text: str, size: int = PASSAGE) -> str:
    """The stretch of text that holds the most, and the rarest, words of the question."""
    wanted = {t: index.rarity(t) for t in terms(query)}
    starts = range(0, max(len(text) - size + STEP, 1), STEP)
    pieces = [text[i : i + size] for i in starts]
    value = [sum(wanted[t] for t in terms(p).keys() & wanted.keys()) for p in pieces]
    return pieces[int(np.argmax(value))]


class Head:
    """The last three layers of an Ettin reranker: from the vector of the first token to one number."""

    def __init__(self, name: str):
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file

        layers = ("2_Dense", "3_LayerNorm", "4_Dense")
        first, norm, last = (
            load_file(hf_hub_download(name, f"{n}/model.safetensors")) for n in layers
        )
        self.first, self.last = first["linear.weight"].T, last["linear.weight"].T
        self.scale, self.shift, self.plus = (
            norm["norm.weight"],
            norm["norm.bias"],
            last["linear.bias"],
        )

    def __call__(self, tokens: np.ndarray) -> np.ndarray:
        x = tokens[:, 0] @ self.first
        x = 0.5 * x * (1 + np.vectorize(erf, otypes=[np.float32])(x / sqrt(2)))  # GELU
        x = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5)
        return (x * self.scale + self.shift) @ self.last + self.plus


class Reranker:
    """Runs on the CPU, without PyTorch."""

    def __init__(self, size: Size = SMALL, threads: int = 4):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.look = size.look
        path = hf_hub_download(size.name, size.file)
        self.model = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.model.get_inputs()}
        self.head = Head(size.name) if size.head else lambda out: out
        self.tokenizer = Tokenizer.from_file(hf_hub_download(size.name, "tokenizer.json"))
        self.tokenizer.enable_truncation(size.tokens, strategy="only_second")
        self.tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id(size.pad), pad_token=size.pad
        )

    def scores(self, query: str, passages: list[str], batch: int = 16) -> np.ndarray:
        out = np.zeros(len(passages), dtype=np.float32)
        # Passages of similar length share a batch, so that little work goes into padding.
        order = np.argsort([len(p) for p in passages])
        for i in range(0, len(order), batch):
            part = order[i : i + batch]
            encoded = self.tokenizer.encode_batch([(query, passages[j]) for j in part])
            inputs = {
                "input_ids": np.array([e.ids for e in encoded]),
                "attention_mask": np.array([e.attention_mask for e in encoded]),
                "token_type_ids": np.array([e.type_ids for e in encoded]),
            }
            inputs = {k: v for k, v in inputs.items() if k in self.inputs}
            out[part] = self.head(self.model.run(None, inputs)[0]).reshape(-1)
        return out


class TorchReranker:
    """The large model with full weights, for a GPU."""

    look = DEEP

    def __init__(self, size: Size = LARGE, device: str = "cuda"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.size, self.device = torch, size, device
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(size.name)
        self.model = AutoModelForSequenceClassification.from_pretrained(size.name, dtype=dtype)
        self.model.to(device).eval()

    def scores(self, query: str, passages: list[str], batch: int = 128) -> np.ndarray:
        out = np.zeros(len(passages), dtype=np.float32)
        order = np.argsort([len(p) for p in passages])
        for i in range(0, len(order), batch):
            part = order[i : i + batch]
            ready = self.tokenizer(
                [query] * len(part), [passages[j] for j in part], truncation="only_second",
                padding=True, max_length=self.size.tokens, return_tensors="pt",
            ).to(self.device)  # fmt: skip
            with self.torch.inference_mode():
                out[part] = self.model(**ready).logits.float().cpu().numpy().reshape(-1)
        return out
