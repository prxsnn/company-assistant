# How this project was evaluated

Read this before an interview. Every number comes from `results/`. The scripts are in [`DATA.md`](DATA.md).

## The answer in one minute

> An assistant like this can fail in four places, so I measure four things, each on its own. Does it show anything forbidden? On 303 questions asked without access, 97% saw a forbidden
> document without the filter and none with it. A second program checks the reader lists themselves against the original records, for all 85 million pairs of a person and a document. Does the search find the right documents? 79% are in the top 10, keyword search alone finds 69%. Does the needed text reach the model? That
> was the surprise: only 36% of the needed facts did, now it is 49%. And is the final answer right? 37% before that fix, 59% after it, on 189 questions never used before. Then I sorted the
> 77 wrong answers by cause. 43 came from the order of the search, so I worked on that, not on a larger model: 82% of the
> needed documents now reach the model instead of 78%.

## 1. Preparing the data

| Step | What was wrong | What I did | Effect |
| --- | --- | --- | --- |
| Text | Chats and emails arrive with line breaks written out as `\n` | Cleaned before indexing | "nHi" becomes "Hi", so the word can be found |
| Names | A plain word splitter breaks `dp-132-usw` or `max_file_size` | Whole names and their parts are both indexed | Codes and names can be found |
| Readers | The benchmark has people and folders, but no permissions | Worked out from its own records: people on an email, owners, channels, folders. The folder rules are mine, in one file | 84,675 lists of readers |
| Labels | 39 pages say "restricted (security/legal)" or similar, 69 other documents "private" or "team-only". The code knew only the exact word "restricted" | Every label that is not on a short list of open ones closes the document | 386 documents lost readers they should never have had |
| Who asks | A permission test needs people | For each question one employee who may open all needed documents, and one who may open none, where they exist | 286 and 303 questions |
| One label | A question listed the same document twice | Counted once, everything scored again | Every row rises by 0.2 points. Reported openly |

## 2. The split

500 questions of the benchmark. Nothing is trained, but there is still a lot to choose: weights, how deep to search, the size of the text pieces, the instructions.

| Part | Questions | Used for |
| --- | ---: | --- |
| Practice | 200 | Every choice |
| Test | 300, of which 282 have documents | The search numbers |
| Fresh part of the test | 189 | The answers. No answer had been written for them before |

**Divided by type of question**, 40% of each of the ten types for practice. A plain random split could leave a rare type, such as the 10 high-level questions, almost out of the test.

**How often was the test part used?** Five times, and never to choose a setting:

| When | What was tried on the test questions | Where its settings came from |
| --- | --- | --- |
| 1 | The six stages of the search | Practice questions |
| 1b | A first answer test with 94 questions. It is withdrawn, and these questions are not used for answers any more | Practice questions |
| 2 | The choice of text for the model: facts in view, then the 189 answers | Practice questions |
| 3 | The better order: recall, then the 189 answers again | Practice questions |
| 4 | Search with permissions, once more after the reader lists were corrected | Nothing was chosen |

One thing did flow back. I sorted the wrong *test* answers by cause, saw that the order of the search was the largest, and worked on that. So the test told me where to look, not which setting to take. A strict reader may call use 3 a
little too kind for that reason. The clean way is a new set of questions after each round. For the rule about declining I did that: 254 cases that this model had never answered.

**Why a fresh part?** While I built the answer check, I had read answers to some test questions. From then on they were no longer a test. So I took them out.

## 3. Leakage: what could go wrong, and what I found

| Risk | Check | Found |
| --- | --- | --- |
| The same document answers a practice and a test question | Document numbers compared | 3 of 282. Without them recall is 78.9% instead of 78.7% |
| Almost the same question in both parts | Words in common | At most 33%, so none |
| The extra search words come from a language model that knows the answers | They are written from the question alone, before any search | It gains 2.7 points, and "+ meaning" 2.6 |
| The judge knows which answer is new | It gets one answer, without the model's name or the way of reading | Hidden |
| **The leak test asks the same reader lists as the filter** | A second program works out the readers from the original records, without shared code | **386 documents that too many people could open. The test had said 0.** Corrected, and 0 of 85 million pairs are left |
| Hidden documents change what a person sees | Results compared with and without them | They did, a little: the rarity of words was counted over all documents. Now only over readable ones |
| The language model saw the benchmark before | Cannot be checked | Stays open. But when a document is missing it is right in only 7%, so it does not answer from memory |

## 4. Metrics, and why these

- **Recall at 10** for the search: the share of the needed documents among the first ten. A wrong document in the list costs little, a missing one makes the answer impossible.
- **Share of questions where something forbidden is shown.** One leak is one too many, so an average over documents would hide it. The 97% without a filter is easy to reach, though: an employee may open 59% of all documents on average,
  so ten random ones nearly always contain a forbidden one. The harder number is 74%: so often the very document with the answer was shown.
- **Right documents with and without the filter**, 73.2% and 76.8%. These people may open every needed document, so the filter can hardly lose one of them. It shows that safety costs nothing, not that it makes the search better.
- **Pairs of person and document that are wrongly open.** The only number here that can find a wrong reader list.
- **Facts in view:** the share of the needed facts in the text the model gets. No model is asked, so it is fast and always the same. It counts by words and misses facts in other words.
- **Right answers**, by a judge with the benchmark's own rules. A declined question is right only when no document answers it.
- **The same question before and after.** Then easy and hard questions cancel out. The sign test only asks: how likely are 48 better and 5 worse, if the change did nothing? Far below 1 in 1,000.
- **Ranges** come from drawing the questions again 5,000 times.

### Would another metric tell another story?

The main metrics were fixed before the test. **The numbers here were added afterwards**, from the saved results (`scripts/19_more_metrics.py`, `results/more_metrics.json`). They compare the ranking for people without a GPU (50 documents) with the one on the GPU (200 documents), on the 282 test questions.

| Search | 50 documents | 200 documents | Range of the gain |
| --- | ---: | ---: | ---: |
| Recall at 8, what the model really reads | 78.1% | 81.7% | 1.0 to 6.3 points |
| Recall at 10 | 79.8% | 82.2% | 0.3 to 4.8 points |
| MRR: how high is the first right document? | 0.745 | 0.807 | 0.031 to 0.093 |
| nDCG at 10: are the right ones near the top? | 0.730 | 0.785 | 0.030 to 0.080 |
| Precision at 8 (best possible: 19.7%) | 13.3% | 14.0% | 0.2 to 1.1 points |
| Questions with every needed document in the 8 | 73.0% | 77.0% | 1.1 to 6.7 points |

- **Why not MRR?** It looks at the first right document only. A question that needs three documents gets full marks with one, and then the answer is wrong. Here every metric agrees that the new ranking is better, so the choice of recall did not decide the result.
- **Why not nDCG?** It rewards a right document at place 1 more than at place 8. The model reads all eight. It fits a results page for people better than this.
- **Why not precision?** Most questions need one document, so 7 of 8 are "wrong" even in a perfect list. 14% looks terrible and is 71% of the best possible.
- **What I would change:** recall at 8 should have been the headline, because the model reads 8. I kept recall at 10, which was fixed first, and show both.

**Declining, as a yes or no decision.** Declining is right when no document has the answer, or none that this person may open. 295 answers after the change:

| | Declined | Right answer | Wrong answer |
| --- | ---: | ---: | ---: |
| Could be answered (174) | 18 | 102 | 54 |
| Could not be answered (121) | 74 | 5 | 42 |

- **Precision 80%, recall 61%, F1 0.70.** When it declines, it is mostly right to. But in 4 of 10 cases where it should decline, it answers. **This looks bad, and it is the weakest part of the assistant.** On 235 new cases it is 84% and 57%. Nearly all of these are people without access, who get an answer from a look-alike document. They never see the forbidden one, and 7 of these 42 wrong answers carried a warning. With the newer warning about loosely fitting sources (section 6) it is more.
- The share of right answers alone would hide this, so this one is worth adding.

**Faithfulness: does every statement stand in the documents shown?** In the product a check in the code looks for numbers and technical names that are in none of the documents the answer names. Meaning was measured outside (`scripts/22_support.py`, `results/support.json`, decision 45): MiniCheck, a small model made for this question, reads each cited sentence next to its source.

| | Sentences | Confirmed |
| --- | ---: | ---: |
| Exam: a right fact in other words | 60 | 58 |
| Exam: next to the source of another question | 60 | 1 |
| Exam: with a changed number | 60 | 5 |
| Cited sentences in right answers | 205 | 152 (74%) |
| Cited sentences in other answers | 190 | 96 (51%) |

It is strict. Of 20 rejected sentences, read next to their source, 14 were supported, 2 partly and 4 not. That makes close to 9 of 10 in all (81% to 95%). In those 4 the fact stood in another of the sources, so the number was wrong and not the fact. **Supported is not the same as right:** in 12 of 54 answers that were not right every sentence was confirmed. They repeat a document about another case.

**Why not Ragas or DeepEval?** Their metrics are the same kind of thing: a prompt to a judge model. The benchmark has its own list of facts for each answer, which is stricter than a general prompt, and any judge has to be tested first (section 5). **Why not BLEU, ROUGE or similarity of meaning?** "Refund in 14 days" and "refund in 40 days" are nearly the same text.

## 5. Can a model judge a model?

Only after it is tested. 89 answers were made by rule, so their truth is known:

| Made-up answer | Gemma 4 12B says "right" | Qwen3.8 27B says "right" |
| --- | ---: | ---: |
| Right, in other words | 22 of 24 | 14 of 15 |
| Only half of the facts | 3 of 24 | 1 of 18 |
| The answer to another question | 0 of 24 | 0 of 15 |
| Right, but with other numbers | 0 of 17 | 0 of 13 |

The writer is from OpenAI, the judges are from Google and Alibaba. On 207 real answers both judges gave the same grade to 91%. Cohen's kappa is 0.82, which takes out the agreement by chance. Qwen was
stopped by its free daily limit, but the order was mixed, so the 207 are a fair sample.

## 6. Challenge, fix, effect

| Challenge | Fix | Effect |
| --- | --- | --- |
| Filtering after the search leaves gaps | Filter first, then choose | 10 results instead of 7.6, and 76.8% instead of 73.2% of the right documents |
| **The document was found, but the answer was not in the text shown** | The room goes to the best pieces of all 8 documents, not to the start of each | Facts in view 36% to 49%, right answers 37% to 59% |
| It answered about a similar case | The model must copy the words that prove each detail, and code looks them up | 7 to 2 of 18 in a small test. In the larger one still 34 of 107 |
| **A look-alike source passes every check of the code** | The ranking model's own score for the source, shown as a warning (decision 48) | On 235 new cases wrong answers without a warning fell from 58 to 32. Without access: 27 to 10 of 89 |
| The model cited nothing in 40 of 157 answers, so good numbers were marked as invented | The sources of its own first step are used (decision 44) | Right answers with a false warning: 20 before, 6 now. Of the marked answers 32% are right, before 53% |
| "40 minutes" passed when the source said "40 hours" | Numbers count with their unit (decision 43) | The hole is closed. In 203 saved answers it had never happened |
| My first answer test ran without the filter and with another model | Repeated with the demo's own model on a free GPU | The old 62% is withdrawn |
| Deleted text stayed in the database file | Overwritten at once | 19 of 20 before, 0 of 100 after |
| **My leak test could not fail: it used the same lists as the filter** | A second program checks the lists against the records | 386 documents with too many readers, now 0. 11 of the 302 people without access had been shown one |
| A planted sentence could send secrets out through a picture in the answer | Only addresses that stand in a source are kept, and the page draws no pictures or links | The browser sent the request before, and none now. 0 of 588 saved answers change |

**Where the 77 wrong answers come from:**

| Cause | Before the fix | Now |
| --- | ---: | ---: |
| A needed document was ranked too low | 45 | 43 |
| No employee may open a needed document | 5 | 5 |
| Found, but the needed part was not shown | 40 | **14** |
| Everything was there, the model got it wrong | 19 | 11 |
| Everything was there, the model declined | 10 | 4 |
| Answered although no document has the answer | 1 | 0 |

The fix did what it was meant to do: the second row fell most. Then the first row was the largest, so I went there.

**The next fix, and a result that is only half good.** The first search holds the needed documents, but ranked them too low. On the practice questions I compared 96 settings: two ranking models, 50, 100 or 200 documents, one or two
passages of each, and four weights. The best was the model already in use, with 200 documents and two passages. Tested once:

| | Before | Now | Better / worse |
| --- | ---: | ---: | ---: |
| Needed documents among the 8 | 78.1% | 81.7% | 17 / 5 |
| Right answers | 112 of 189 | 116 of 189 | 21 / 17 |

The search gain is proven (1.0 to 6.4 points), the gain in answers is not. 189 questions can show a jump of 23 points, but not one of 2: the model words its answers anew each time, and that moves grades in both directions. To prove 2 points I would need several
thousand questions. I say that openly and keep the change, because the search gain is real and costs no quality.

**And the 82%?** With every needed document found, 82% of the answers were right in the old order and 74% in the new one. 115 questions had all documents both times: 96 right before, 90 after (9 better, 15 worse, p = 0.31). 18 have them only
now, 8 of those are right. So the drop is partly chance and partly that the newly found ones are harder.

**The same for people without a GPU** (decision 46, tested once): a small ranking model from 2026 instead of one from 2021, and two passages instead of one.

| 282 test questions, no GPU | Before | Now | Range of the gain | Better / worse |
| --- | ---: | ---: | ---: | ---: |
| Needed documents among the 8 | 72.9% | 76.9% | 1.0 to 7.0 points | 23 / 7 |
| Top 10 | 74.2% | 77.8% | 0.7 to 6.6 points | 21 / 8 |
| Seconds on 4 cores | 1.0 | 2.9 | | |

How the answers change with it was not measured.

**What is left.** With the new order, 35 answers are not right although every document was there. 10 of them were declined by my own rule for missing details, which is too careful there. In the other 25 the model got a detail wrong or left it out. I did
not loosen the rule: I saw these cases on test questions, and the rule also protects people without access.

**Why does it answer when it should decline?** Section 4 shows the weakest number of the project: it declines in 74 of 121 cases where it should (61%). 5 of the other answers are right by luck of a second document. I read the other 42.

- **The place in the code:** `not_stated` in `src/company_assistant/answer.py`. The model copies a quote for each detail of the question. The code checks that the quote stands in the source, but not that it says the same as the detail.
- **Example.** The question is about repeated heartbeat frames in a stream. The model proves this detail with "duplicate tokens billed", which really stands in the source, about another incident. So the check passes.
- **How often** (a case can have several): in 23 of 42 at least one quote shares no word with its detail. In 10 the best source holds less than half of the question's words, by weight. In 3 the model lists no detail at all, and the code lets that pass.
  7 of the 42 carry a warning.

**The fix I tried:** decline when the best source that the answer names covers less than a set share of the question's words. Rare words count more. It needs no model (`scripts/20_same_case.py`). On the same 296 saved answers:

| Decline below | Declines when it should, of 121 | Precision of declining | Right answers left, of 102 | Wrong answers left, where it could be right |
| --- | ---: | ---: | ---: | ---: |
| As it is | 74 (61%) | 80% | 102 | 54 |
| 40% | 77 (64%) | 79% | 102 | 51 |
| 45% | 82 (68%) | 79% | 101 | 51 |
| **50%** | **87 (72%)** | **74%** | **97** | **46** |
| 55% | 91 (75%) | 70% | 91 | 43 |
| 60% | 94 (78%) | 67% | 88 | 40 |

I had read these answers, so they can suggest a rule but not prove it. The proof is a run on 254 cases that this model never answered (`notebooks/decline_test_on_a_free_gpu.ipynb`). It also tries a second check: the
same model compares its sources with the question. The rule for choosing was written down first: lose at most 5% of the right answers, and of what is left take the one that declines best.

**A better sign, found later:** the ranking model gives each source a number for how well it fits the question. I had used it for the order only. Declining when the best named source is below 2.15 finds 93 of 113 cases (82%, before 60%), and costs 5 of 99 right answers. These are the same saved answers without the
14 cases that decision 37 closes. That is 5.05%, a hair above my own limit, so I did not call it the winner. It went to the same new test, next to the winner, with the conditions written down before (decision 47).

**The test on new cases, once.** 235 count, 2 replies failed and 17 were closed by decision 37.

| | Declines when it should, of 95 | Precision of declining | Right answers left, of 86 |
| --- | ---: | ---: | ---: |
| As it is | 54 (57%) | 84% | 86 |
| The winner: few shared words, or the model itself says another case | 73 (77%) | 72% | 80 |
| Ranking score below 2.15 | 79 (83%) | 75% | 80 |

**The gain holds and the price is too high.** Both cost 7.0% of the right answers, and I had allowed 5%. So neither decides about declining. The score is now used as a warning, which takes no answer away:

| Wrong answers without any warning, new cases | Before | Now |
| --- | ---: | ---: |
| Asked with access, of 146 | 31 (21%) | 22 (15%) |
| Asked without access, of 89 | 27 (30%) | 10 (11%) |

For that, 12 of 86 right answers carry a warning, before 6. Using the score as a warning is an idea from after the test, but the limit was fixed before it (decision 48).

## 7. What this does not prove

- The company is simulated. The search was also run on real customer questions to Wix (61% to 76%), the permissions could not be.
- The answers are from gpt-oss-20b, the smallest of the demo's three models. The larger ones were not tested at this size, because the free service allows too few answers.
- For scale: the best of three systems in the benchmark's paper gets 69% right, with GPT-5.4 as writer and as judge, on all 500 questions and without permissions. The numbers here have another judge and other questions, so this is a rough comparison.
- The extra search words come from Nemotron 3 Ultra, written once. The demo asks gpt-oss-120b first. With the older small second look they were worth 1.4 points, so that is about what bad words could cost.
- Only listed documents count as right. If another document also holds the answer, the search gets no credit. So recall is a careful number, and the 5 right answers of people without access show that such documents exist.
- 8 of the 296 questions of the answer test were answered with a page that its label closes (decision 37). Without them the result is the same, 36% to 59%.
- Some types are small: 5 to 15 questions. Do not quote their numbers alone.
- For 5 of the 189 questions no employee may open the needed document, so they could not be answered. Without them it is 38% to 61%. See decision 35.
- The people are chosen so that they may open everything needed. In use, someone may be allowed to open only a part.

## 8. Questions to expect

**Why was the first evaluation wrong, and how did you notice?**
By checking each number against the code that made it. The text said that people with access asked, but that script had no filter, and it used a model the demo does not use. So I repeated the test instead of changing the text.

**Why not use Ragas or DeepEval?**
They are libraries of judge questions, such as "is this sentence supported?". I needed the benchmark's own rules, so that the numbers mean the same as in the paper, and a judge I had tested. The ideas are the same:
recall of the context is my search and facts-in-view number, faithfulness is my number check plus MiniCheck, answer correctness is the judge.

**59% sounds low. Is the model bad?**
With every document found, 82% are right. When one is missing, 7%. So most of the loss happens before the model reads anything. For scale: the best of three systems in the benchmark's paper reaches 69% with GPT-5.4, a much larger model, and without permissions.

**Could your leak test have failed at all?**
Not for a wrong reader list. It asked the same list as the filter. When I saw that, I wrote a second program that starts from the original records, and it found 386 documents that were too open. A test must be able to say no.

**Why not take the 10 best results by hand and say it works?**
Because then I would have tested what I already knew. The questions were fixed before, and all 189 count, also the ones where the model gave no usable reply.

**How do you know the gain is not luck?**
48 questions got better and 5 got worse. If the change did nothing, both would be about the same.

**What would you do with one more week?**
A sign that finds the wrong case without taking right answers away, new practice questions for the rule that declines too often, the same test with the largest of the three models, and a pilot with real employees who mark wrong answers.

## 9. Do it again

```bash
python scripts/18_leakage_checks.py                                              # seconds
python scripts/21_permission_audit.py                                            # the reader lists against the records, 15 seconds and a 5 GB clone
python scripts/11_answer_test.py openai/gpt-oss-20b                              # or the notebook, on a free GPU
python scripts/17_second_look.py pack                                            # then notebooks/second_look_on_a_free_gpu.ipynb
python scripts/13_judge_answers.py gemma4-judge
python scripts/16_second_judge.py groq:qwen/qwen3.8-27b gemma4-judge
python scripts/15_answer_report.py gpt-oss-20b-colab gemma4-judge qwen3.8-27b gpt-oss-20b-look2    # every number of parts 5 and 6
python scripts/19_more_metrics.py gpt-oss-20b-colab gemma4-judge                 # the added metrics of part 4
python scripts/20_same_case.py fit                                               # then choose, test and warn: the fixes for declining, on the saved answers
python scripts/22_support.py                                                     # does the source support the sentence? Needs PyTorch
python scripts/23_fusion.py                                                      # adding scores against adding ranks
python scripts/24_second_look_cpu.py choose                                      # the ranking model without a GPU
```
