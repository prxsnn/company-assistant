"""Second look: read the question and the best passage of each candidate together.

Two sizes. The small model takes about a second for 50 passages on a laptop CPU. The large one finds
more, and needs a GPU or patience: about 10 seconds on 4 CPU cores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lexical import Lexical
from .text import terms

PASSAGE, STEP = 1200, 600


@dataclass(frozen=True)
class Size:
    name: str
    file: str
    tokens: int
    pad: str


SMALL = Size(
    "cross-encoder/ms-marco-MiniLM-L6-v2", "onnx/model_qint8_avx512_vnni.onnx", 320, "[PAD]"
)
LARGE = Size("Alibaba-NLP/gte-reranker-modernbert-base", "onnx/model_int8.onnx", 400, "[PAD]")


def best_passage(index: Lexical, query: str, text: str, size: int = PASSAGE) -> str:
    """The stretch of text that holds the most, and the rarest, words of the question."""
    wanted = {t: index.rarity(t) for t in terms(query)}
    starts = range(0, max(len(text) - size + STEP, 1), STEP)
    pieces = [text[i : i + size] for i in starts]
    value = [sum(wanted[t] for t in terms(p).keys() & wanted.keys()) for p in pieces]
    return pieces[int(np.argmax(value))]


class Reranker:
    """Runs on the CPU with 8-bit weights."""

    def __init__(self, size: Size = SMALL, threads: int = 4):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        path = hf_hub_download(size.name, size.file)
        self.model = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.model.get_inputs()}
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
            out[part] = self.model.run(None, inputs)[0].reshape(-1)
        return out


class TorchReranker:
    """The large model with full weights, for a GPU."""

    def __init__(self, size: Size = LARGE, device: str = "cuda"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.size, self.device = torch, size, device
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(size.name)
        self.model = AutoModelForSequenceClassification.from_pretrained(size.name, dtype=dtype)
        self.model.to(device).eval()

    def scores(self, query: str, passages: list[str]) -> np.ndarray:
        batch = self.tokenizer(
            [query] * len(passages), passages, truncation="only_second", padding=True,
            max_length=self.size.tokens, return_tensors="pt",
        ).to(self.device)  # fmt: skip
        with self.torch.inference_mode():
            return self.model(**batch).logits.float().cpu().numpy().reshape(-1)
