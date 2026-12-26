"""Collect the files for a Hugging Face Space in the folder space-upload.

python deploy/make_space.py
"""

import shutil
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "space-upload"
# The shared GPU of Hugging Face supports only some versions of PyTorch. This is the newest one on its list
# (https://huggingface.co/docs/hub/spaces-zerogpu, December 2026).
TORCH = "torch==2.13.0"
HEADER = """---
title: Company assistant
emoji: 🔐
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
startup_duration_timeout: 1h
app_file: app.py
python_version: "3.12"
license: mit
short_description: Each employee gets answers only from what they may read
---

# Company assistant

Two employees ask the same question about 511,962 documents of a simulated company. Each one gets an answer only from
documents they may open, with its sources.

The documents come from [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) (MIT).
The first start builds the index and takes a few minutes.
"""


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    for folder in ("src", "access"):
        ignore = shutil.ignore_patterns("__pycache__", "*.egg-info")
        shutil.copytree(ROOT / folder, OUT / folder, ignore=ignore)
    shutil.copy(ROOT / "app.py", OUT)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    # The Space brings gradio and spaces itself.
    needs = project["dependencies"] + project["optional-dependencies"]["gpu"]
    needs = [TORCH if n.startswith("torch>") else n for n in needs]
    (OUT / "requirements.txt").write_text("\n".join(needs) + "\n")
    (OUT / "README.md").write_text(HEADER, encoding="utf-8")
    print("Upload everything inside", OUT)


if __name__ == "__main__":
    main()
