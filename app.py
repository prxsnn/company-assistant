"""The demo: two employees ask the same question, and see what each of them may know.

Hugging Face Spaces runs this file. On a laptop: python app.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))  # a Space does not install the package
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from company_assistant.answer import NOTHING, ModelError
from company_assistant.answer import as_plain_text as plain
from company_assistant.app import assistant_from_environment
from company_assistant.assistant import Reply
from company_assistant.build import main as build
from company_assistant.rerank import DEEP, NoGpu, Reranker, TorchReranker

INDEX = Path(os.environ.get("INDEX", "index"))
if not INDEX.exists():
    size = os.environ.get("DOCUMENTS")
    build(INDEX, Path(__file__).parent / "access", int(size) if size else None, os.cpu_count() or 2)


class SharedGpu:
    """The large second look on a free shared GPU, and the small one when no GPU is free."""

    look = DEEP

    def __init__(self):
        import spaces

        self.large, self.instead = spaces.GPU(duration=15)(TorchReranker().scores), Reranker()

    def scores(self, query: str, passages: list[str]):
        try:
            return self.large(query, passages)
        except Exception as error:  # the daily minutes are used up, or the queue is too long
            print("no GPU:", type(error).__name__, flush=True)
            raise NoGpu from error


ASSISTANT = assistant_from_environment(SharedGpu() if os.environ.get("SPACES_ZERO_GPU") else None)
PEOPLE = ASSISTANT.library.permissions.people
EXAMPLES = [
    [
        "marissa_cole",
        "noah_patel",
        "What was the agreed condition and timing for approving the additional senior infrastructure "
        "engineering hire under the hiring freeze plan?",
    ],
    [
        "karthik_iyer",
        "noah_patel",
        "In the EdgePath evaluation, what did we offer instead of matching the competitor's "
        "50 percent discount?",
    ],
    [
        "ava_chen",
        "laura_bennett",
        "How often should facilities water the snake plants in the office?",
    ],
]
INTRO = """# Company assistant
Ask about {n:,} documents of a simulated company: chats, emails, tickets, code reviews and files.
Each person gets an answer only from what **they** may open. Each answer names its sources, and every number in it is
checked against them."""


def label(person: str) -> str:
    p = PEOPLE[person]
    return f"{p['name']}, {p['title']}"


def shown(reply: Reply) -> tuple[str, str]:
    """The answer as Markdown, and what happened on the way."""
    readable = next((s["readable"] for s in reply.trace if s["step"] == "search"), 0)
    head = f"*May open {readable:,} documents*\n\n"
    if reply.answer.declined:
        body = NOTHING
    else:
        body = " ".join(
            plain(c.text) + (f" ⚠️ *{plain(c.problem)}*" if c.problem else "")
            for c in reply.answer.claims
        )
        if reply.answer.other_case:
            body = (
                "⚠️ *The best source here fits the question only loosely. "
                f"It may be about another case.*\n\n{body}"
            )
        if reply.answer.not_stated:
            lost = ", ".join(f"“{plain(d)}”" for d in reply.answer.not_stated)
            body = (
                f"⚠️ *No source here states {lost}, so check that this is the right case.*\n\n{body}"
            )
        cited = {n for c in reply.answer.claims for n in c.cites}
        rows = [
            f"{n}. **{plain(s.title)}** ({s.kind}{', ' + s.changed if s.changed else ''})"
            for n, s in enumerate(reply.sources, 1)
            if n in cited
        ]
        body += "\n\n**Sources**\n\n" + "\n".join(rows) if rows else ""
    lines = []
    for s in reply.trace:
        what = ", ".join(s.get("words", s.get("problems", [])))
        lines.append(
            f"- **{s['step']}** {s.get('seconds', '')} {'s' if 'seconds' in s else ''} {plain(what)}"
        )
    return head + body, "\n".join(lines)


LIMIT = (
    "This demo uses a free AI service that answers only a few questions a minute. "
    "It is a limit of the free demo, not an error."
)
WAITING = f"⏳ Waiting for the free AI service, up to a minute. {LIMIT}"


async def answer(person: str, question: str) -> tuple[str, str]:
    if len(question.strip()) < 3:
        return "Please write a question.", ""
    if not os.environ.get("MODEL_KEY"):
        return "The secret MODEL_KEY is missing. Add it in the settings of this Space.", ""
    try:
        return shown(await ASSISTANT.ask(person, question.strip()[:2000]))
    except ModelError:
        return f"There is no answer right now. {LIMIT} Please try again in a few minutes.", ""


async def both(left: str, right: str, question: str):
    """Both answers. While one waits for the language model, the page says why."""
    tasks = [asyncio.create_task(answer(person, question)) for person in (left, right)]
    shown_before = None
    while open_tasks := [task for task in tasks if not task.done()]:
        await asyncio.wait(open_tasks, timeout=0.5)
        if ASSISTANT.writer.waiting:
            now = [text for t in tasks for text in (t.result() if t.done() else (WAITING, ""))]
            if now != shown_before:
                shown_before = now
                yield now
    yield [text for task in tasks for text in task.result()]


def page() -> gr.Blocks:
    choices = sorted((label(p), p) for p in PEOPLE)
    with gr.Blocks(title="Company assistant") as demo:
        gr.Markdown(INTRO.format(n=int(ASSISTANT.library.alive.sum())))
        question = gr.Textbox(label="Question", lines=2)
        with gr.Row():
            left = gr.Dropdown(choices, value=EXAMPLES[0][0], label="First employee")
            right = gr.Dropdown(choices, value=EXAMPLES[0][1], label="Second employee")
        ask = gr.Button("Ask as both", variant="primary")
        with gr.Row():
            answers, steps = [], []
            for _ in range(2):
                with gr.Column():
                    answers.append(gr.Markdown(container=True))
                    with gr.Accordion("What happened", open=False):
                        steps.append(gr.Markdown())
        outputs = [answers[0], steps[0], answers[1], steps[1]]
        gr.Examples(EXAMPLES, [left, right, question])
        gr.on([ask.click, question.submit], both, [left, right, question], outputs)
    return demo


if __name__ == "__main__":
    page().queue(max_size=20, default_concurrency_limit=2).launch()
