# Company assistant

Everyone wants an assistant that knows all company documents. Then the intern asks what the CTO earns.
This one answers questions over **511,962 documents**, and each person gets answers **only from what they may open**.

**Try it:** [the demo on Hugging Face](https://huggingface.co/spaces/prxsxnn/company-assistant). Ask one question as two employees.

**Results**

- **Permissions.** 302 questions were asked by an employee without access to the answer. Without a filter, **97.4%** of them were shown
  a forbidden document. With it, **none** were. On the 285 questions asked by an employee with access, the filter found more of the right
  documents: 76.4% instead of 73.0%.
- **Search.** On 282 questions kept aside, **77.5%** of the right documents are in the top 10. Keyword search alone finds 69.0%.
- **Answers.** Of 94 graded answers to test questions, **62%** were right. When the search had found every needed document it was 79%,
  and 0 of 15 when it had found none. The next gain is in the search, not in the writing.

- **No misleading substitutes.** Someone without access used to get an answer about a similar case, without a warning, in 7 of 18 tests. Now the assistant must show
  that its source is about the right case, and it happens in 2 of 18.

![The same question asked by two people](docs/images/demo.png)

*The same question, asked by two people. Marissa may open the email with the answer. Noah may not, and is not told that it exists.*

## How it works

```mermaid
flowchart LR
    Q[Question<br/>+ signed login] --> F[Documents this<br/>person may open]
    F --> K[Keywords<br/>best 500]
    K --> M[Meaning<br/>best 50]
    M --> C[Second look<br/>best 8]
    C --> P{May they<br/>still open it?}
    P --> W[Model writes,<br/>with sources]
    W --> N{Is every number<br/>in its source?}
    N -->|no, once| W
    N -->|yes| A[Answer]
```

1. **Filter first.** Every document gets a yes or no for this person before anything is chosen. Half a million checks take
   about 3 milliseconds, because documents share 84,632 lists of readers.
2. **Search in three steps.** Keywords find names and codes. Meaning breaks ties. A cross-encoder reads the question and the best
   passages together.
3. **Check the answer.** The model names a source after each sentence. Code, not a model, looks for every number and
   technical name in that source.
4. **Live changes.** New, edited and removed documents, and new readers, count at once. The large index stays as it is.

Who may read what comes from the company's own records: people on an email, file owners, folders, chat channels and pages
marked "restricted". Which department opens which folder is set in [`permissions.yaml`](permissions.yaml).

## Results

### Permissions

Each question was asked by one employee who may read all of its documents, and one who may read none.

![Permissions](results/figures/permissions.png)

Filtering after choosing also leaks nothing, but leaves 7.6 results of 10 on average.

### Search

![Search](results/figures/search.png)

| Search | Top 5 | Top 10 | 95% range of the top 10 | Time on 4 CPU cores |
| --- | ---: | ---: | ---: | ---: |
| Keywords | 64.7% | 69.0% | 63.9 to 74.1 | 0.03 s |
| + meaning | 65.4% | 71.5% | 66.5 to 76.6 | 0.03 s |
| + extra words from a model | 66.5% | 74.2% | 69.5 to 79.1 | one model call |
| + second look, small model | 68.7% | 75.0% | 70.2 to 79.8 | 1.2 s |
| **+ second look, large model** | 70.7% | 77.5% | 72.9 to 82.0 | 11 s, made for a GPU |

For comparison, the [benchmark's paper](https://arxiv.org/abs/2605.05253) reports 68.4% for keyword search and 46.0% for OpenAI's large embedding
model, on all questions. It has no permissions, so these numbers were measured without them too.

**On real questions**, with the same settings: 200 written by customers of Wix and 200 taken from their support chats, over 6,221 help
articles. This search has no extra words and uses the small model.

| Search, top 10 | Written by customers | From support chats |
| --- | ---: | ---: |
| Keywords | 61.4% | 55.8% |
| + meaning | 66.1% | 62.3% |
| **+ second look, small model** | **73.4%** | **70.7%** |

The second look helps much more here than in the simulated company, where the small model adds less than a point. Real people rarely know the
right name for what they want.

### Answers

100 test questions, each asked by an employee who may open the needed documents, with the small second look. An open model from NVIDIA wrote the
answers. OpenAI's open model gpt-oss-120b graded them with the benchmark's instructions. 6 answers were lost in batched requests, so 94 were graded.

| | Answers | Right |
| --- | ---: | ---: |
| All | 94 | 62% (52 to 71) |
| Every needed document was found | 68 | 79% |
| Some were found | 7 | 1 of 7 |
| None was found | 15 | 0 of 15 |
| There is no answer, or no single document | 4 | 3 of 4 |

A second judge, Qwen3.8 27B from Alibaba, graded the same answers: 59% right, and the same grade as the first judge on 83 of the 88 answers that were not refusals.

The number check marked 5 answers, and 3 of those were wrong. Of the 89 unmarked answers, 63% were right. So a mark is a warning, but
no mark is not a promise.

**Asked by someone without access.** No forbidden document ever reaches the model. But at first it declined only 8 of 16 such questions. The other
8 times it answered from another document that looks alike, for example about a different incident. That is not a leak, but it can mislead.

Telling the model to be stricter changed nothing: gpt-oss-120b answered 6 of 10 such questions before and the same 6 after. So the model now has to copy, for
each detail of the question, the words of the source that state it, and code looks them up. With half of the details missing it declines, with fewer
it shows a warning. Tested on questions that were not used to build this, each with the old and the new instructions, with gpt-oss-120b and
gpt-oss-20b together:

| Asked by | Answers | Wrong without a warning, before | after | Right, before | after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Someone without access | 18 | 7 | **2** | 0 | 0 |
| Someone with access, needed document found | 14 | 5 | 5 | 7 | 6 |
| Someone with access, nothing needed found | 6 | 4 | 3 | 0 | 0 |

It does what it was built for, and people with access lose little. It does not make the other answers better: in the second row the
model read the right document and still missed a detail. The test is small, because the free plan allows about 37 answers per model and day. Qwen3.8 27B graded.

### Speed

One server process on 4 CPU cores, over HTTP, all 511,962 documents, 167 different people:

| Searches at once | Without the second look, p50 / p95 | With the small model, p50 / p95 |
| ---: | ---: | ---: |
| 1 | 32 / 51 ms | 1.3 / 1.5 s |
| 4 | 130 / 207 ms | 5.2 / 5.9 s |
| 16 | 516 / 621 ms | 19.0 / 20.2 s |

The second look is the bottleneck: about one search a second on a CPU, against 30 without it. The server uses about 2 GB of memory, 3.4 GB
with the small model.

## Run it

Python 3.12 or newer. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,demo]"
pytest                                                  # 63 tests, offline, a few seconds
python -m company_assistant.build --documents 30000     # downloads 1.4 GB, then takes half a minute
python app.py                                           # the demo, on http://localhost:7860
```

Copy `.env.example` to `.env` and add a model key. The build without `--documents` indexes everything: 3 minutes on 4
cores, 5 GB of disk and about 6 GB of memory.

**As a service:** `uvicorn company_assistant.app:from_environment --factory --env-file .env`

**With Docker:** `docker build -t company-assistant .` then `docker run -p 8000:8000 -v assistant:/state --env-file .env company-assistant`

**Online for free:** [`docs/DEPLOY.md`](docs/DEPLOY.md) puts the demo on a Hugging Face Space.

## API

| Endpoint | Who | Purpose |
| --- | --- | --- |
| `POST /ask` | Employee | Answer with sources, checked claims and a trace |
| `GET /search?q=` | Employee | The best documents, without scores |
| `PUT /documents/{id}` | Admin | Add or replace a document. Without readers, nobody can see it |
| `PUT /documents/{id}/readers` | Admin | Change who may read it |
| `DELETE /documents/{id}` | Admin | Remove it and erase its text |
| `GET /health`, `GET /metrics` | Anyone | Health check, Prometheus metrics |

Employees send `Authorization: Bearer <token>`. In a company the login system issues the token. Here `Tokens` in `service.py`
stands in for it. Every access is logged with the person and the documents, never with their text. Full reference at `/docs`.

## Limits

- **The company is simulated.** Real company chats are not public. The search was also run on real questions, see above.
- **Folder rules are mine.** The benchmark has folders and people, but no permissions.
- **The filter is only as good as the reader lists.** If the source system is wrong, so is the filter.
- **The number check is not a truth check.** A sentence can copy the right number and still draw the wrong conclusion.
- **Word rarity is counted over all documents,** also hidden ones. Scores are never shown, but the order can depend on them a little.
- **Questions that need many documents are weak.** Among those that ask for a complete list, 41% of the right documents are found.
- **It can answer about the wrong case.** When the right document is hidden or not found, a similar one may be used. See Answers above.
- **Removed documents leave their word counts in the index** until the next build. Their text is erased at once.
- **One server process.** Several would need a shared database and a message when something changes.

## Files

```
src/company_assistant/   the search, permissions, answers and web service
app.py                   the demo with two employees
permissions.yaml         which department may open which folder
access/                  readers and dates of all documents, 1.4 MB
scripts/                 numbered experiments, 01 to 08
results/                 every number and chart in this file
tests/                   63 tests
docs/                    study guide, interview questions, data and deployment
```

Data: [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) and
[WixQA](https://huggingface.co/datasets/Wix/WixQA), both MIT. [`docs/DATA.md`](docs/DATA.md) shows how to rebuild every result.

Built with an AI assistant. [`DECISIONS.md`](DECISIONS.md) records each choice and the experiment behind it.
