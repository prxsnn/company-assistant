"""Speed and memory of a running service, for search with permissions.

TOKEN_SECRET=... uvicorn company_assistant.app:from_environment --factory
TOKEN_SECRET=... python scripts/07_load.py <name>
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from company_assistant.questions import FILE
from company_assistant.service import Tokens


async def main(name: str) -> None:
    people = list(json.loads(Path("access/people.json").read_text()))
    questions = pd.read_parquet(FILE)["question"].tolist()
    tokens = Tokens(os.environ["TOKEN_SECRET"])
    rng = np.random.default_rng(42)
    out = {}
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=300) as client:

        async def one() -> tuple[float, dict]:
            headers = {"authorization": f"Bearer {tokens.sign(str(rng.choice(people)))}"}
            begin = time.perf_counter()
            reply = await client.get(
                "/search", params={"q": str(rng.choice(questions))}, headers=headers
            )
            reply.raise_for_status()
            return time.perf_counter() - begin, reply.json()["ms"]

        await asyncio.gather(*(one() for _ in range(4)))  # bring the files into memory
        for users, count in ((1, 20), (4, 5), (16, 3)):
            times, steps = [], []

            async def user(count=count, times=times, steps=steps) -> None:
                for _ in range(count):
                    seconds, ms = await one()
                    times.append(seconds)
                    steps.append(ms)

            begin = time.perf_counter()
            await asyncio.gather(*(user() for _ in range(users)))
            out[str(users)] = {
                "p50 ms": round(1000 * float(np.percentile(times, 50))),
                "p95 ms": round(1000 * float(np.percentile(times, 95))),
                "searches per second": round(len(times) / (time.perf_counter() - begin), 1),
                "median ms of each step": pd.DataFrame(steps).median().round(1).to_dict(),
            }
            print(users, out[str(users)], flush=True)
    file = Path("results/speed.json")
    kept = json.loads(file.read_text()) if file.exists() else {}
    file.write_text(json.dumps({**kept, name: out}, indent=1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
