"""Send several questions in one request, because the free model plan allows 50 requests a day.

The assistant does not know about this: it calls `write` once for each question, as in production.
The calls wait until every running question needs the model, and then travel together. Each question
keeps its own sources, and the model is told to use only those.
"""

import asyncio
import json
import re
import time

import httpx

from company_assistant.answer import ModelError

INTRO = """Below are {n} separate tasks. Do each one on its own: use only the sources inside that \
task, never those of another. Reply with one block for each task, in this exact form:
<<<TASK 1>>>
Question: the first ten words of the question of task 1
the reply to task 1
<<<TASK 2>>>
Question: the first ten words of the question of task 2
the reply to task 2

The rules for each task:
{system}"""

OUTRO = """

That was the last task. Now reply with all {n} blocks, <<<TASK 1>>> to <<<TASK {n}>>>, one after \
another. Follow the rules for each block, also the citations like [2] after every sentence."""


class Batch:
    def __init__(self, model: str, size: int, limit: int, log, **options):
        self.model, self.size, self.limit, self.log = model, size, limit, log
        self.room = options.pop("max_tokens", 16000)
        self.options = options
        self.waiting: list[tuple[str, str, asyncio.Future]] = []
        self.running, self.requests = 0, 0
        self.client = httpx.AsyncClient(timeout=240)

    async def write(self, system: str, prompt: str) -> str:
        future = asyncio.get_running_loop().create_future()
        self.waiting.append((system, prompt, future))
        self.flush()
        return await future

    def flush(self) -> None:
        if self.waiting and len(self.waiting) >= self.running:
            jobs, self.waiting = self.waiting, []
            for system in {j[0] for j in jobs}:
                same = [j for j in jobs if j[0] == system]
                for i in range(0, len(same), self.size):
                    asyncio.get_running_loop().create_task(
                        self.send(system, same[i : i + self.size])
                    )

    async def send(self, system: str, jobs: list) -> None:
        if self.size == 1:
            [(_, prompt, future)] = jobs
            try:
                future.set_result(await self.call(system, prompt))
            except ModelError as error:
                future.set_exception(error)
            return
        tasks = [f"<<<TASK {n}>>>\n{prompt}" for n, (_, prompt, _) in enumerate(jobs, 1)]
        try:
            end = OUTRO.format(n=len(jobs))
            text = await self.call(
                INTRO.format(n=len(jobs), system=system), "\n\n".join(tasks) + end
            )
            parts = re.split(r"<<<TASK (\d+)>>>", text)
            if len(parts) < 2 * len(jobs) + 1:
                self.log(f"incomplete reply: {text[:500]!r}")
            replies = {int(n): t.strip() for n, t in zip(parts[1::2], parts[2::2], strict=True)}
        except ModelError as error:
            for *_, future in jobs:
                future.set_exception(ModelError(str(error)))
            return
        for n, (_, prompt, future) in enumerate(jobs, 1):
            first, _, rest = replies.get(n, "").partition("\n")
            asked = prompt.split("\nQuestion: ", 1)[1].split()[:5]
            if first.removeprefix("Question:").split()[:5] == asked:
                future.set_result(rest)
            else:  # missing, or the model mixed up two tasks
                self.log(f"task {n} does not match its question: {first[:80]!r}")
                future.set_exception(ModelError("no reply for this task"))

    async def call(self, system: str, prompt: str) -> str:
        if self.requests >= self.limit:
            raise ModelError("the limit for this run is reached")
        self.requests += 1
        begin = time.time()
        body = {
            "model": self.model.removeprefix("groq:"),
            "temperature": 0,
            "max_tokens": self.room,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            **self.options,
        }
        name = self.model.removeprefix("groq:")
        host = "openrouter.ai/api/v1" if name == self.model else "api.groq.com/openai/v1"
        url = f"https://{host}/chat/completions"
        for wait in (20, 40, 65, None):
            reply = await self.client.post(
                url, json=body, headers={"Authorization": "Bearer unused"}
            )
            try:
                data = reply.json()
                choice = data["choices"][0]
                text = choice["message"]["content"] or ""
                usage = data.get("usage", {})
                self.log(f"{self.model} {len(prompt)} chars {round(time.time() - begin)} s {usage}")
                if name != self.model:  # Groq's free plan reads 8,000 tokens a minute
                    await asyncio.sleep(usage.get("total_tokens", 0) / 8000 * 60)
                if self.size == 1 and choice.get("finish_reason") == "length":
                    raise ModelError("the reply was cut off")
                return text
            except (ValueError, KeyError, IndexError):
                self.log(f"{reply.status_code} {reply.text[:300]}")
                if "per-day" in reply.text or "per day" in reply.text:
                    self.limit = 0  # nothing more today
                    raise ModelError("the daily limit is reached") from None
                if wait is None or reply.status_code == 404:
                    raise ModelError(str(reply.status_code)) from None
                await asyncio.sleep(wait)
        raise ModelError("unreachable")


def as_json(text: str) -> dict:
    return json.loads(re.search(r"\{.*\}", text, re.S)[0])
