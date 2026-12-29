"""Start the service from environment variables.

uvicorn company_assistant.app:from_environment --factory
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from fastapi import FastAPI

from .answer import ChatModel, Fallback
from .assistant import Assistant
from .library import Library
from .rerank import FULL, LARGE, SMALL, Reranker
from .service import Tokens, create_app

# The start of a key tells the service. Free models are often down or over their limit, so there are
# several, and each has its own limit. The first that answers is used.
SERVICES = {
    "gsk_": (
        "https://api.groq.com/openai/v1",
        "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b",
    ),
    "": (
        "https://openrouter.ai/api/v1",
        "z-ai/glm-5.3:free,google/gemma-4-31b-it:free,prime-intellect/intellect-4:free",
    ),
}


def models(prefix: str) -> list[ChatModel]:
    """The language models of MODEL_KEY or SECOND_KEY. MODEL_URL and MODEL_NAME go before the defaults."""
    key = os.environ.get(f"{prefix}_KEY", "").strip()
    url, names = next(s for start, s in SERVICES.items() if key.startswith(start))
    url = os.environ.get(f"{prefix}_URL") or url
    names = os.environ.get(f"{prefix}_NAME") or names
    return [ChatModel(url, key, name.strip()) for name in names.split(",")]


def assistant_from_environment(reranker=None) -> Assistant:
    env = os.environ
    if reranker is None and env.get("SECOND_LOOK", "small") != "off":
        reranker = Reranker(LARGE if env.get("SECOND_LOOK") == "large" else SMALL)
    library = Library.load(Path(env.get("INDEX", "index")), reranker)
    if env.get("FIT_CHECK", "on") != "off":
        library.judge = Reranker(FULL)
    writer = Fallback(models("MODEL") + (models("SECOND") if env.get("SECOND_KEY") else []))
    return Assistant(library, writer, room=int(env.get("ROOM", "19200")))


def from_environment() -> FastAPI:
    env = os.environ
    # Without a secret from outside, tokens stop working after a restart. That is safe.
    tokens = Tokens(env.get("TOKEN_SECRET") or secrets.token_hex(32))
    audit = Path(env.get("AUDIT_LOG", "audit.jsonl"))
    return create_app(assistant_from_environment(), tokens, env.get("ADMIN_KEY", ""), audit)
