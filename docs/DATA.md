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
| `03_leaks.py` | 302 questions asked without access, 285 with access | 1 minute |
| `04_answers.py` | Lets the assistant answer. Needs a model key, stops at the free daily limit and continues later | limited by the free plan |
| `05_judge.py` | Grades the answers | limited by the free plan |
| `09_other_case.py` | Compares the old and the new instructions, from the saved answers | seconds |
| `06_real_questions.py` | The same search on real customer questions to Wix | 10 minutes |
| `07_load.py` | Load test against a running server | a few minutes |
| `08_figures.py` | Charts | seconds |

`results/extra_terms.json` holds the extra search words, written once by `nvidia/nemotron-3-ultra-550b-a55b:free`, so the search
results can be repeated without a key.

## Sources

| Source | Used for | Licence |
| --- | --- | --- |
| [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) | 511,962 documents, 500 questions, employee directory | MIT |
| [WixQA](https://huggingface.co/datasets/Wix/WixQA) | 6,221 help articles, 400 real questions | MIT |

The makers of EnterpriseRAG-Bench ask that its text is not used to train language models. Nothing was trained on it here.

`access/` is made from that benchmark: 167 invented employees, 84,632 lists of readers, and the date of each document.
