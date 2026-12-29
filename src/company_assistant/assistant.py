"""From a question to a checked answer.

    words -> search -> write -> check
                         ^        |
                         +--------+  a claim failed the check (once)

The model never chooses what may be read. It only sees text that `Library.text` gives out for this
person, and that call asks about permission again.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .answer import SYSTEM, Answer, ModelError, Source, Writer, check, named, prompt
from .library import Hit, Library
from .reading import share_room

READ = 8  # documents that the model may read from
ROOM = 19_200  # characters of all of them together, which fits the minute of a free plan
WORDS = """Employees ask questions about documents inside a company that runs an LLM inference cloud \
(hosted API, dedicated clusters, GPUs, enterprise customers). The search engine matches words, and \
people often describe things in other words than the documents do.
Write up to 10 search terms that the right document probably contains and the question does not: the \
technical name, product name, abbreviation, code-style identifier, or the usual word for what is \
described. Give fewer terms if the question already uses exact words.
Reply with a JSON list of strings only."""
REPAIR = """

Your last answer was:
{answer}

An automatic check found these problems:
{problems}
Write the answer again. Fix each of these sentences from the sources, or leave it out."""


class State(TypedDict, total=False):
    person: str
    question: str
    extra: list[str]
    sources: list[Source]
    reply: str
    answer: Answer
    repaired: bool
    trace: list[dict]


@dataclass
class Reply:
    answer: Answer
    sources: list[Source]
    trace: list[dict] = field(default_factory=list)


class Assistant:
    def __init__(
        self,
        library: Library,
        writer: Writer,
        extra_words: bool = True,
        repair: bool = True,
        room: int = ROOM,
    ):
        self.library, self.writer = library, writer
        self.extra_words, self.repair = extra_words, repair
        self.room = room
        self.known_words: dict[str, asyncio.Future[list[str]]] = {}
        graph = StateGraph(State)
        graph.add_node("words", self._words)
        graph.add_node("search", self._search)
        graph.add_node("write", self._write)
        graph.add_node("check", self._check)
        graph.add_edge(START, "words")
        graph.add_edge("words", "search")
        graph.add_conditional_edges("search", self._after_search, ["write", END])
        graph.add_edge("write", "check")
        graph.add_conditional_edges("check", self._after_check, ["write", END])
        self.graph = graph.compile()

    async def ask(self, person: str, question: str) -> Reply:
        start: State = {"person": person, "question": question, "trace": []}
        end = await self.graph.ainvoke(start)
        answer = end.get("answer") or Answer("", declined=True)
        return Reply(answer, end.get("sources", []), end["trace"])

    async def _words(self, state: State) -> State:
        if not self.extra_words:
            return {"extra": []}
        begin = time.perf_counter()
        question = state["question"]
        if question not in self.known_words:
            if len(self.known_words) >= 1000:
                self.known_words.clear()
            # Two people with the same question share one call. The words come from the question alone.
            self.known_words[question] = asyncio.ensure_future(self._ask_words(question))
        words = await asyncio.shield(self.known_words[question])
        if not words:
            self.known_words.pop(question, None)
        return {"extra": words, "trace": [*state["trace"], _step("words", begin, words=words)]}

    async def _ask_words(self, question: str) -> list[str]:
        try:
            found = re.search(r"\[.*\]", await self.writer.write(WORDS, question), re.S)
            return [str(w)[:60] for w in json.loads(found[0])][:10] if found else []
        except (ModelError, ValueError):
            return []  # the search works without them

    async def _search(self, state: State) -> State:
        begin = time.perf_counter()
        person, question = state["person"], state["question"]
        found = await asyncio.to_thread(self.library.search, person, question, READ, state["extra"])
        texts = [(hit, self.library.text(person, hit.number)) for hit in found.hits]
        # None: access was taken away, or the document removed, since the search.
        texts = [(hit, text) for hit, text in texts if text is not None]
        sources, ids = [], []
        for (hit, _), shown in zip(texts, self._shown(person, question, texts), strict=True):
            if shown:
                kind = f"{hit.source} ({hit.status})" if hit.status else hit.source
                sources.append(Source(hit.number, hit.title, kind, hit.changed, shown))
                ids.append(hit.id)
        step = _step(
            "search", begin, readable=found.readable, ms=found.ms,
            found=ids,
        )  # fmt: skip
        return {"sources": sources, "trace": [*state["trace"], step]}

    def _shown(self, person: str, question: str, found: list[tuple[Hit, str]]) -> list[str]:
        """The part of each document that the model reads."""
        documents = [(hit.score, text) for hit, text in found]
        return share_room(self.library.seen_by(person), question, documents, self.room)

    async def _write(self, state: State) -> State:
        begin = time.perf_counter()
        text = prompt(state["question"], state["sources"])
        if "answer" in state:
            wrong = [f"- {c.text}: {c.problem}" for c in state["answer"].claims if c.problem]
            text += REPAIR.format(answer=state["answer"].text, problems="\n".join(wrong))
        try:
            reply = await self.writer.write(SYSTEM, text)
        except ModelError:
            if "answer" not in state:
                raise
            reply = state["answer"].text  # no repair, so the marked answer stays
        out: State = {"reply": reply, "trace": [*state["trace"], _step("write", begin)]}
        if "answer" in state:
            out["repaired"] = True
        return out

    async def _check(self, state: State) -> State:
        begin, sources = time.perf_counter(), state["sources"]
        answer = check(state["reply"], state["question"], sources)
        if not answer.declined:
            use = [sources[n - 1].number for n in named(state["reply"], len(sources))]
            answer.fit = await asyncio.to_thread(
                self.library.fit, state["person"], state["question"], use
            )
        problems = [c.problem for c in answer.claims if c.problem]
        step = _step(
            "check", begin, declined=answer.declined, problems=problems,
            not_stated=answer.not_stated, fit=answer.fit,
        )  # fmt: skip
        return {"answer": answer, "trace": [*state["trace"], step]}

    def _after_search(self, state: State) -> str:
        return "write" if state["sources"] else END

    def _after_check(self, state: State) -> str:
        again = self.repair and not state["answer"].supported and not state.get("repaired")
        return "write" if again else END


def _step(name: str, begin: float, **more) -> dict:
    return {"step": name, "seconds": round(time.perf_counter() - begin, 3), **more}
