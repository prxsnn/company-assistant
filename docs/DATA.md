# Fetch the data and rebuild the results

```bash
pip install -e ".[dev,experiments]"
python -m company_assistant.build            # downloads 1.4 GB, writes a 4.9 GB index, 3 minutes on 4 cores
mkdir -p data && cd data
hf download onyx-dot-app/EnterpriseRAG-Bench --repo-type dataset --local-dir erag
hf download Wix/WixQA --repo-type dataset --local-dir wixqa
cd ..
export PYTHONPATH=src
```

| Script | What it does | Time on 4 cores |
| --- | --- | --- |
| `01_permissions.py` | Works out readers and dates from the benchmark's original records. The result is in `access/`, so you can skip it. Needs a 5 GB clone | 1 minute |
| `02_search.py dev`, then `test` | Recall after each part of the search | 10 minutes, and about an hour for the large model |
| `03_leaks.py` | 303 questions asked without access, 286 with access | 1 minute |
| `04_answers.py` | Lets the assistant answer. Needs a model key, stops at the free daily limit and continues later | limited by the free plan |
| `05_judge.py` | Grades the answers | limited by the free plan |
| `09_other_case.py` | Compares the old and the new instructions, from the saved answers | seconds |
| `10_reading.py` | How many of the needed facts the model gets to see. `search` first, then `compare` | about half an hour |
| `11_answer_test.py`, `13_judge_answers.py` | The answer test and its grades. `notebooks/answer_test_on_colab.ipynb` runs both on a free GPU | about 3 hours |
| `14_live_changes.py` | Changes documents and access while people search, and kills the server | about 15 minutes |
| `15_answer_report.py`, `16_second_judge.py` | Every number of the answer test, a second judge, and the cause of each wrong answer | seconds, and about 50 minutes for the judge |
| `17_second_look.py` | Compares models that put the found documents in a better order | a GPU |
| `19_more_metrics.py` | MRR, nDCG, precision, and declining as a yes or no decision | seconds |
| `20_same_case.py` | Three checks that make it decline when a source is about another case. `fit`, then `choose`, `test` and `warn` | 5 minutes. The one that asks a model needs a GPU |
| `21_permission_audit.py` | Works out the readers a second time from the records and compares all 85 million pairs. Needs the clone of `01` | 15 seconds |
| `22_support.py` | Does the cited source support each sentence? An exam for MiniCheck, then the saved answers | 25 minutes, needs PyTorch |
| `23_fusion.py` | Adding scores against adding ranks | 1 minute |
| `24_second_look_cpu.py` | Compares small ranking models for people without a GPU | an hour, then seconds |
| `18_leakage_checks.py` | Do practice and test questions share documents or wording? | seconds |
| `06_real_questions.py` | The same search on real customer questions to Wix | 10 minutes |
| `07_load.py` | Load test against a running server | a few minutes |
| `08_figures.py` | Charts | seconds |

The notebooks ask for a zip file. It holds `src`, `scripts`, the questions, and `data/readings.jsonl.gz` (from `10_reading.py pack`), for the second one also
`data/candidates.jsonl.gz` (from `17_second_look.py pack`).

`results/extra_terms.json` holds the extra search words, written once by `nvidia/nemotron-3-ultra-550b-a55b:free`, so the search
results can be repeated without a key.

## Sources

| Source | Used for | Licence |
| --- | --- | --- |
| [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) | 511,962 documents, 500 questions, employee directory | MIT |
| [WixQA](https://huggingface.co/datasets/Wix/WixQA) | 6,221 help articles, 400 real questions | MIT |

The makers of EnterpriseRAG-Bench ask that its text is not used to train language models. Nothing was trained on it here.

`access/` is made from that benchmark: 167 invented employees, 84,675 lists of readers, and the date of each document.
