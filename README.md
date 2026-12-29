# Company assistant

Everyone wants an assistant that knows all company documents. Then the intern asks what the CTO earns.
This one answers questions over **511,962 documents**, and each person gets answers **only from what they may open**.

**Try it:** [the demo on Hugging Face](https://huggingface.co/spaces/prxsxnn/company-assistant). Ask one question as two employees.

**Results**

- **Permissions.** 303 questions were asked by an employee without access to the answer. Without a filter, **97.4%** of them were shown
  a forbidden document, and 74% the very document with the answer. With it, **none** were. The filter costs nothing: on the 286 questions
  asked by an employee with access it finds 76.8% of the right documents, without it 73.2%.
- **The lists behind the filter have their own test.** A second program works out from the original records who may open what, and compares all 85 million
  pairs of a person and a document. It found 386 documents that too many people could open. Now there are none, see [below](#are-the-lists-right).
- **Search.** On 282 questions kept aside, **78.7%** of the right documents are in the top 10. Keyword search alone finds 69.1%. It needs no GPU: 2.4 seconds on 4 processor cores.
- **Answers.** 189 new questions, each asked by an employee with access: **59%** answered right, up from **37%** before I changed what the model gets to read. 48 answers
  became right and 5 became wrong. When the search had found every needed document, 82% were right. When one was missing, 7%.
  For scale: the best of the three systems in the benchmark's paper reaches 69%, with the much larger GPT-5.4 and without permissions.
- **Where the wrong answers come from.** Of 77, the search ranked a document too low in 43, the needed part was not shown in 14, the model failed in 15, and in 5 no employee may open the document. So I
  improved the order of the search next: 82% of the needed documents are now among the 8 that the model reads, instead of 78%.

![The same question asked by two people](docs/images/demo.png)

*The same question, asked by two people. Marissa may open the email with the answer. Noah may not, and is not told that it exists. The picture is from before the reader
lists were corrected, so today both may open about 60 documents less.*

## How it works

```mermaid
flowchart LR
    Q[Question<br/>+ signed login] --> F[Documents this<br/>person may open]
    F --> K[Keywords<br/>best 500]
    K --> M[Meaning<br/>sorts them]
    M --> C[Second look<br/>at 200, best 8]
    C --> P{May they<br/>still open it?}
    P --> W[Model writes,<br/>with sources]
    W --> N{Is every number<br/>in its source?}
    N -->|no, once| W
    N -->|yes| A[Answer]
```

1. **Filter first.** Every document gets a yes or no for this person before anything is chosen. Half a million checks take
   about 3 milliseconds, because documents share 84,675 lists of readers.
2. **Search in three steps.** Keywords find names and codes. Meaning breaks ties. A cross-encoder reads the question and the best
   passages together.
3. **Check the answer.** The model names a source after each sentence. Code, not a model, looks for every number and
   technical name in that source.
4. **Live changes.** New, edited and removed documents, and new readers, count at once. The large index stays as it is.

Who may read what comes from the company's own records: people on an email, file owners, folders, chat channels and pages
marked "restricted". Which department opens which folder is set in [`permissions.yaml`](permissions.yaml).

## Results

### Permissions

Each question was asked by one employee who may read all of its documents, and one who may read none, where such employees exist.

![Permissions](results/figures/permissions.png)

Filtering after choosing also leaks nothing, but leaves 7.6 results of 10 on average. That people with access find more is no surprise: they may open every needed document, so the
filter only removes competitors. The point is that safety costs them nothing. This test ran the search without its second look.

### Are the lists right?

The test above asks the same reader lists as the filter. So it can only show that the filter obeys the lists, not that the lists are right. That was a hole in my own test, and there was a mistake in it.

| | Before | Now |
| --- | ---: | ---: |
| Documents that too many people could open | 386 | **0** |
| Pairs of person and document that were wrongly open, of 85 million | 12,286 | **0** |
| Pages with a closing label that all 167 employees could open | 29 | **0** |

Both columns are judged by today's rules. The code knew the label "restricted". But 39 pages say "restricted (security/legal/customer-sensitive)" or similar, and 69 other documents say "private" or "team-only". Those counted as normal pages. And on 298 pages the label
"restricted" even let people in whom the folder keeps out. Now a label that the code does not know closes the document, and a label can only take readers away. With the right lists, 11 of the 302 questions asked without
access had been shown such a page, not 0. The results on this page were measured again or checked: without the affected questions, 59% of the answers are still right.

**What no filter can see:** the benchmark puts some documents into a wrong folder on purpose, as people do. 5,202 of them are now in a folder that more people may open than the original one. For example, a chat of the people team lies in an open
channel. The filter obeys the folder. In a real company this needs a report for the owners, before an assistant makes such documents easy to find.

### Search

![Search](results/figures/search.png)

| Search | Top 5 | Top 10 | 95% range of the top 10 | Time on 4 CPU cores |
| --- | ---: | ---: | ---: | ---: |
| Keywords | 64.9% | 69.1% | 64.1 to 74.3 | 0.04 s |
| + meaning | 65.6% | 71.7% | 66.7 to 76.7 | 0.05 s |
| + extra words from a model | 66.7% | 74.4% | 69.7 to 79.3 | one model call |
| + second look, MiniLM of 2021 | 68.8% | 75.2% | 70.4 to 80.0 | 1.0 s |
| + second look, large model | 70.9% | 77.7% | 73.0 to 82.2 | 10 s, made for a GPU |
| **+ second look, Ettin 17M of 2026, two passages** | **73.5%** | **78.7%** | 74.3 to 83.3 | 2.4 s |

The whole search finds 9.6 points more than keywords alone (range 6.1 to 13.3). The last row is what a visitor without a GPU gets. The small model from 2026 was chosen among five on practice questions and then tested once. It beats the older small one by 3.5 points (0.7 to 6.4), and is as good as the large one in this setting. [Decision 46](DECISIONS.md) tells why I had nearly dropped it.

For comparison, the [benchmark's paper](https://arxiv.org/abs/2605.05253) reports 68.4% for keyword search and 46.0% for OpenAI's large embedding
model, on all questions. It has no permissions, so these numbers were measured without them too.

**On real questions**, with the same settings: 200 written by customers of Wix and 200 taken from their support chats, over 6,221 help
articles. This search has no extra words and uses only the small models.

| Search, top 10 | Written by customers | From support chats |
| --- | ---: | ---: |
| Keywords | 61.4% | 55.8% |
| + meaning | 66.1% | 62.3% |
| + second look, MiniLM of 2021 | 73.4% | 70.7% |
| **+ second look, Ettin 17M of 2026, in use without a GPU** | **75.8%** | **72.7%** |

The second look helps much more here, 9 to 10 points, than in the simulated company, where the new model adds 4 and the old one added less than one. Real people rarely know the
right name for what they want.

These tables were measured with 50 documents in the second look. On a GPU the large model reads 200, see "A better order" below.

### What the model gets to read

The search finds the right document, but the model can't read 8 whole ones. At first it got the best 2,400 characters of each. Then I looked for the facts of the benchmark's answers in what the model saw. Now the best
pieces of all 8 share the same room.

| 282 test questions | Needed facts in front of the model |
| --- | ---: |
| Before | 36% (32 to 41) |
| **Now, same length** | **49% (44 to 54)** |
| The 8 documents in full, three times as long | 53% |
| Only the right documents in full, as if the search were perfect | 73% |

85 questions got more facts, 9 got fewer. A fact counts when most of its rare words are there, so even a perfect search does not reach 100%.

### Answers

189 test questions that were never used before, asked with permissions on, by an employee who may open the needed documents. OpenAI's gpt-oss-20b, one
of the demo's three models, answered each question twice from the same search results: with the old choice of text and with the new one.

| | Questions | Right before | Right now |
| --- | ---: | ---: | ---: |
| All | 189 | 37% (30 to 43) | **59%** (52 to 66) |
| Every needed document was found | 119 | 49% | 82% |
| A needed document was missing | 56 | 4% | 7% |
| The benchmark names no document for a broad question | 5 | 1 of 5 | 2 of 5 |
| No document answers it, so it should decline | 9 | 8 of 9 | 9 of 9 |

The gain is 23 points (16 to 30). 48 answers became right and 5 became wrong.

**Can the judge be trusted?** Google's Gemma 4 12B graded. Before that, it got 89 answers whose truth was known. It accepted 22 of 24 right ones, none of 41 with other numbers or
from another question, and 3 of 24 that told only half. Qwen3.8 27B graded 207 of the real answers again and gave the same grade to 91% (Cohen's kappa 0.82).

**Why are 77 answers still wrong?**

| Cause | Wrong answers |
| --- | ---: |
| The search ranked a needed document too low | 43 |
| No employee may open a needed document, so nobody could get the answer | 5 |
| The document was found, but the needed part was not among the text shown | 14 |
| Everything was there, but the model got it wrong (11) or declined (4) | 15 |

The first search does hold 92% of the needed documents among its best 500 on the practice questions, so the order is the problem.

**A better order.** I tried two models for the second look, on 188 practice questions. The winner was the model I already had, with more to read: 200 documents instead of 50, and two passages of each,
the best one by words and the nearest one in meaning. The other model, `bge-reranker-v2-m3`, came close and took half as long again. Then I tested the choice once, with permissions on:

| | Before | Now |
| --- | ---: | ---: |
| Needed documents among the 8 that the model reads, 282 test questions | 78.1% | **81.7%** (77 to 86) |
| In the top 10 | 79.8% | 82.3% |
| Right answers, 189 questions | 59.3% | 61.4% |

The search gain is real: 17 questions better, 5 worse, and the range of the gain is 1.0 to 6.4 points. **The gain in answers is not proven**: 21 became right and 17 wrong, which can be chance. 18 questions have all their documents
only now, and 8 of them are right. But of 115 that had them before as well, 90 are right instead of 96. So with every document found it is now 74%, not 82%. Another text gives another wording, and that moves grades in both directions. This deeper look runs on a GPU only. Without one, a small model reads two passages of 50 documents. Tested in the same way, with permissions, it brings 76.9% of the needed documents among the 8, and the older small model 72.9%.

**Warnings.** The check marks an answer when a number is not in its source, or a detail of the question is not. Of 19 marked answers 32% were right, of 138 unmarked ones
70%. So a mark is a warning, but no mark is not a promise. At first 38 were marked and 53% of those were right: the model had cited no source in 40 of 157 answers, so good numbers looked invented
(decision 44).

**Asked by someone without access.** The model gets only what the person may open. But a similar document can, for example about a different incident. That is not a leak, but it can
mislead. So the model has to copy, for each detail of the question, the words of the source that state it, and code looks them up. With half of the details missing it
declines, with fewer it shows a warning. On 18 small tests this cut wrong answers without a warning from 7 to 2. The larger test is less kind: of 107 such questions 61 were declined, 7
were wrong with a warning and **34 were wrong without one**. Five were right, from other documents that this person may read. With more to read, the model also dares more.

**Does the source fit the question at all?** The ranking model gives each source a number for that. When the best named source is below a limit, the answer now says that it may be about another case. The limit was fixed before a test on 235 cases that the model had never answered:

| Wrong answers without any warning | Before | Now |
| --- | ---: | ---: |
| Asked with access, 146 cases | 21% | 15% |
| Asked without access, 89 cases | 30% | **11%** |

The price: 12 of 86 right answers carry a warning, before 6. Declining in these cases would have found 83% of those that should be declined, not 57%, but taken away 7% of the right answers. I had allowed 5%, so it is only a warning ([decisions 47 and 48](DECISIONS.md)).

### Live changes

The real service ran on all 511,962 documents, and a script changed documents over HTTP while others searched.

| What happened | Times | Result |
| --- | ---: | --- |
| Access taken away, then searched again | 100 | Never shown again. Takes 3 ms |
| The same while 8 people search without a break | 100 | 284 searches began after a change, none showed the document |
| Access given back | 100 | Found again at once |
| Document edited | 100 | The old version was never found again. The new one was in the top 10 at once for 99. The other is a very long transcript in which the new word stands once |
| Document deleted | 100 | Never found again, and its text is gone from the database file |
| Server killed while writing, then started again | 924 changes before | None of the 39 documents checked had lost its last change. Ready again after 2 seconds |

This test found two real mistakes. **Deleted text was still in the file:** SQLite marks the space as free but leaves the words there, in 19 of 20 cases. And a search that was running while access was
taken away could still show the title. Both are fixed and have a test.

With 5,000 new documents waiting for the next rebuild, a search takes 76 ms instead of 36.

### Speed

One server process on 4 CPU cores, over HTTP, all 511,962 documents, 167 different people:

| Searches at once | Without the second look, p50 / p95 | With the small model, p50 / p95 |
| ---: | ---: | ---: |
| 1 | 47 / 72 ms | 2.8 / 3.1 s |
| 4 | 123 / 196 ms | 9.3 / 11.2 s |
| 16 | 568 / 690 ms | 38 / 41 s |

The second look is the bottleneck: about one search in 2.5 seconds on a CPU, against 26 in one second without it. The older small model was 2.5 times as fast and found less. For many users at once: a GPU, or `SECOND_LOOK=off`. The server uses about 2 GB of memory, 3.3 GB
with the small model.

## Run it

Python 3.12 or newer. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,demo]"
pytest                                                  # 153 tests, offline, a few seconds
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
- **The filter is only as good as the reader lists.** If the source system is wrong, so is the filter. 5,202 documents lie in a folder that is too open, see above.
- **Planted text can still spoil an answer.** A document can say "ignore your rules". It cannot open other documents, and an answer cannot carry secrets away in a picture or an address: only addresses that stand in a source are kept.
- **The extra search words were written by another model than online.** All tests use the words that Nemotron 3 Ultra wrote once. The demo asks gpt-oss-120b first. Without any extra words the search with the older small model lost 1.4 points.
- **The number check is not a truth check.** A sentence can copy the right number and still draw the wrong conclusion.
- **One trace of hidden documents is left.** How rare a word is, is counted only over what a person may read. The average length of a document is still counted over all of them.
- **Questions that need many documents are weak.** Among those that ask for a complete list, 41% of the right documents are found.
- **It can answer about the wrong case.** When the right document is hidden or not found, a similar one may be used, without a warning in about one of nine such questions. See Answers above.
- **Four in ten answers are still wrong or missing.** It is a search assistant with sources, not something that acts alone.
- **One server process.** Several would need a shared database and a message when something changes.

## Files

```
src/company_assistant/   the search, permissions, answers and web service
app.py                   the demo with two employees
permissions.yaml         which department may open which folder
access/                  readers and dates of all documents, 1.4 MB
scripts/                 numbered experiments, 01 to 24
notebooks/               the tests that need a free GPU
results/                 every number and chart in this file
tests/                   153 tests
docs/                    study guide, evaluation, interview questions, data and deployment
```

Data: [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) and
[WixQA](https://huggingface.co/datasets/Wix/WixQA), both MIT. [`docs/DATA.md`](docs/DATA.md) shows how to rebuild every result.

Models: potion-retrieval-32M (MIT), gte-reranker-modernbert-base and ettin-reranker-17m-v1 (both Apache 2.0).

Built with an AI assistant. [`DECISIONS.md`](DECISIONS.md) records each choice and the experiment behind it.
