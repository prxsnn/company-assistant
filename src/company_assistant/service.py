"""The assistant as a web service.

Who is asking comes from a signed token, never from the request itself. In a company, the login
system (SSO) would issue that token. `sign` stands in for it here.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import PlainTextResponse
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .answer import NOTHING, ModelError
from .assistant import Assistant

log = logging.getLogger("assistant")


class Tokens:
    """A person's name with an end time and a signature that only this server can make."""

    def __init__(self, secret: str):
        if len(secret) < 16:
            raise ValueError("the secret must have at least 16 characters")
        self.secret = secret.encode()

    def sign(self, person: str, seconds: int = 3600) -> str:
        body = f"{person}.{int(time.time()) + seconds}"
        return f"{body}.{self._mark(body)}"

    def person(self, token: str) -> str | None:
        body, _, mark = token.rpartition(".")
        if not body or not hmac.compare_digest(mark.encode(), self._mark(body).encode()):
            return None
        person, _, end = body.rpartition(".")
        return person if int(end) > time.time() else None

    def _mark(self, body: str) -> str:
        return hmac.new(self.secret, body.encode(), hashlib.sha256).hexdigest()


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class Document(BaseModel):
    source: str = Field(max_length=40)
    title: str = Field(max_length=500)
    text: str = Field(max_length=200_000)
    changed: str = Field("", pattern=r"^(\d{4}-\d{2}-\d{2})?$")
    # Without readers nobody can find the document. Forgetting them must not open it to everyone.
    readers: list[str] = Field(default_factory=list)


class Readers(BaseModel):
    readers: list[str]


def create_app(assistant: Assistant, tokens: Tokens, admin_key: str, audit: Path) -> FastAPI:
    library = assistant.library
    registry = CollectorRegistry()
    asked = Counter("assistant_questions", "Questions by result", ["result"], registry=registry)
    took = Histogram(
        "assistant_seconds", "Time of a step", ["step"], registry=registry,
        buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
    )  # fmt: skip
    # The search uses every core, so a few at a time finish sooner than many at once.
    room = asyncio.Semaphore(4)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if hasattr(assistant.writer, "close"):
            await assistant.writer.close()

    app = FastAPI(title="Company assistant", version="1.0.0", lifespan=lifespan)

    def person(authorization: str = Header("")) -> str:
        found = tokens.person(authorization.removeprefix("Bearer "))
        if found is None or found not in library.permissions.people:
            raise HTTPException(401, "a valid token is needed")
        return found

    def admin(x_admin_key: str = Header("")) -> None:
        if not admin_key or not hmac.compare_digest(x_admin_key.encode(), admin_key.encode()):
            raise HTTPException(403, "the admin key is needed")

    def note(**what) -> None:
        """One line for each access, without the text that was read."""
        with audit.open("a") as file:
            file.write(json.dumps({"time": round(time.time(), 3), **what}) + "\n")

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "documents": int(library.alive.sum()), "revision": library.revision}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return generate_latest(registry).decode()

    @app.get("/search")
    async def search(
        q: str = Query(min_length=2, max_length=2000),
        k: int = Query(10, ge=1, le=50),
        who: str = Depends(person),
    ) -> dict:
        async with room:
            found = await asyncio.to_thread(library.search, who, q, k)
        note(person=who, action="search", documents=[h.id for h in found.hits])
        # Scores are left out. They depend a little on documents this person may not know about.
        rows = [
            {"id": h.id, "source": h.source, "title": h.title, "changed": h.changed}
            for h in found.hits
        ]
        return {"results": rows, "ms": found.ms}

    @app.post("/ask")
    async def ask(body: Question, who: str = Depends(person)) -> dict:
        try:
            async with room:
                reply = await assistant.ask(who, body.question)
        except ModelError as error:
            asked.labels("model error").inc()
            raise HTTPException(
                503, "the language model did not answer, please try again"
            ) from error
        answer = reply.answer
        sure = answer.supported and not answer.not_stated and not answer.other_case
        result = "declined" if answer.declined else "answered" if sure else "flagged"
        asked.labels(result).inc()
        for step in reply.trace:
            if "seconds" in step:
                took.labels(step["step"]).observe(step["seconds"])
        ids = {s.number: library.hit(s.number, 0).id for s in reply.sources}
        note(person=who, action="ask", result=result, documents=list(ids.values()))
        return {
            "answer": answer.text or NOTHING,
            "declined": answer.declined,
            "not_stated": answer.not_stated,
            "maybe_other_case": answer.other_case,
            "claims": [vars(c) for c in answer.claims],
            "sources": [
                {
                    "n": n,
                    "id": ids[s.number],
                    "source": s.kind,
                    "title": s.title,
                    "changed": s.changed,
                }
                for n, s in enumerate(reply.sources, 1)
            ],
            "trace": [{k: v for k, v in s.items() if k != "readable"} for s in reply.trace],
        }

    @app.put("/documents/{id_}", dependencies=[Depends(admin)])
    def put(id_: str, body: Document) -> dict:
        number = library.put(id_, **body.model_dump())
        note(person="admin", action="put", documents=[id_])
        return {"number": number, "revision": library.revision}

    @app.delete("/documents/{id_}", dependencies=[Depends(admin)])
    def delete(id_: str) -> dict:
        removed = library.remove(id_)
        if not removed:
            raise HTTPException(404, "no such document")
        note(person="admin", action="delete", documents=[id_])
        return {"removed": removed, "revision": library.revision}

    @app.put("/documents/{id_}/readers", dependencies=[Depends(admin)])
    def share(id_: str, body: Readers) -> dict:
        changed = library.share(id_, body.readers)
        if not changed:
            raise HTTPException(404, "no such document")
        note(person="admin", action="share", documents=[id_], readers=body.readers)
        return {"changed": changed, "revision": library.revision}

    return app
