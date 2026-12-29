# Decision log

Each entry says what was decided, what was tried, and what the numbers said. "Dev" means the 188 questions used
for choices, "test" the other 282. Every setting was chosen on dev, and each choice was tried on test once. But there were several choices, so the test
questions were used more than once in total. Part 2 of `docs/EVALUATION.md` lists every use.

## 1. Permissions first, search second

Many projects build a good search and add access control later. Here the filter shaped the design: every document
gets a score, so the filter can act before anything is chosen. A vector database that returns its best 10 does not allow that
unless it supports filters inside the search.

## 2. A simulated company, because real ones do not publish their chats

EnterpriseRAG-Bench has 511,962 documents in nine tools and 500 questions with known answers. It is the largest public
set of this kind. The price is that people are simulated. To check that the search does not only fit this
simulation, it also ran with the same settings on real customer questions to Wix.

## 3. Readers from the company's own records, not random labels

Random permissions would be easy to filter and prove nothing. The original records name the people on each email,
the owner of each file, the folder, the channel, and pages marked "restricted". They give 84,675 different lists of
readers. Which department opens which folder is my own decision, in `permissions.yaml`.

## 4. Clean before indexing

Chats, emails and transcripts contain line breaks written as the characters `\n`. Without cleaning, the letter n sticks to
the next word. This was found by reading raw documents, not by an error.

## 5. Keyword search as the base

On dev it finds 71.6% of the right documents in the top 10. The benchmark's paper reports 68.4% for BM25 on all questions,
and 46.0% for a large embedding model. Company questions are full of names and codes.

## 6. My own BM25 instead of a search server

The filter needs a score for every document, and the whole project has to run free on one machine. The code is about 100
lines, and a question takes about 25 ms. In a company I would use OpenSearch with the same filter.

## 7. Static embeddings instead of a transformer

A transformer would need many hours for 2.6 million passages on this CPU. Static ones take half a minute. Alone they find
only 36.8% on dev, but mixed in at 20% they lift 71.6% to 75.2%.

## 8. Comparing only 500 documents by meaning (an idea that was deleted)

The first version compared the question with all 2.6 million passages, half a second for each question. Comparing only the 500
best by keywords found the same: 75.2% against 75.3%. The large search was removed.

## 9. Extra words from a language model

Many questions describe a thing without its name. A model now writes up to 10 words that the right document may contain. They
count 20%. On dev the top 10 did not change (75.2% to 75.1%), but the top 50 improved from 85.4% to 86.7%, and
the second look works on those.

## 10. Splitting a question into several searches (did not help)

A model split each question into one to four searches, and their results were mixed in at five different weights. On dev the top 10 stayed at
75 to 76%. Questions that need several documents gained a little, others lost it. It would cost time for nothing, so it is
not in the product.

## 11. Letting the model search again (removed)

An earlier version told the model that it may ask for one more search when a fact is missing. In 158 questions it never
did. It answered from what it had, or said what was missing. The step was removed.

## 12. A second look, but not alone

A cross-encoder that reads question and passage together lifts dev from 75.1% to 78.9%. Trusted alone it is worse than
not using it, about 64% in the first trial. It never saw this company's codes. An equal mix was best.

On the test questions the small model added only 0.8 points (range -1.5 to 3.0), so the gain on dev was partly luck. On real customer
questions to Wix it added 7 to 8 points.

## 13. Two sizes of the second look

The large model is better, 81.5% on dev. On test it adds 3.2 points (range 0.8 to 5.9) and lifts the whole search from 69.1% to 77.7%. But it takes
about 10 seconds on a CPU. So the online demo uses it on a
GPU, and a laptop uses the small one, about one second. (Decision 46 replaced the small one.)

## 14. Filter before choosing

Three ways were compared, on 303 questions asked by an employee without access to the answer and 286 asked by one with access. Without
permissions, 97.4% of the people without access were shown something forbidden. Removing forbidden results from
the best 10 leaks nothing but leaves 7.6 results. Filtering first leaks nothing, always fills the list, and finds slightly more for people
with access (76.8% against 73.2%), because hidden documents no longer take up places. Part of that gain is built in: these people may open every needed document, so
the filter only removes competitors. The honest claim is "costs nothing", not "makes search better".

## 15. Do not reveal that something is hidden

"You may not open this" tells a person that it exists. The assistant says that it found nothing the person can open. The
API returns no scores either. Entry 29 explains why even the order could once hint at hidden documents.

## 16. Fail closed

An unknown person sees nothing, not even public documents. A new document without readers is visible to nobody. Records that could
not be matched (3 of them) are visible to nobody.

## 17. Small changes in memory, the big index untouched

Edits, removals and new readers must work at once, and a rebuild takes minutes. New documents are scored with the same formula
from a small list. A test compares the score of a new document with its indexed twin.

## 18. Building the index in 16 parts

The first build needed 13.9 GB of memory, too much for a normal laptop. Term ids are spread evenly over 64 bits, so their
first four bits now split the postings into 16 parts that are sorted one at a time. It needs 5.7 GB, takes 3 minutes instead of
4.6, and every file is identical to the old one.

## 19. The bug with new names

A test added a document about "Project Rocket" and could not find it. Words that no old document contains had rarity zero. Exactly the
newest names were invisible. They now count as the rarest.

## 20. Check numbers and names with code

After each sentence the model names a source. Code then looks for every number and technical name in that source. The first
version compared pieces of text, so "10" was found in "110". It now compares whole numbers. It also raised false alarms:
"kv-cache" against "KV cache", "95th-percentile" against "p95", and a source that stands only at the end of a paragraph. Names are now
compared by letters and digits, amounts by their number, and a source also covers the sentences before it in the same paragraph.
Two of these were found by looking at the demo page, not by a test.

## 21. Batches of four in the experiments

The free plan allows 50 requests a day, so several questions travel in one request. With eight, the model mixed them up:
two answers belonged to other questions. Now there are four, and each reply must repeat the start of its question, or it is
thrown away. The product sends one question for each request.

## 22. A judge from another maker

*This was the first answer test. It ran without the permission filter and with a model that the demo does not use, so its 62% no longer counts. Decision 32 replaced it.*

Answers are written by a model from NVIDIA and graded by OpenAI's open gpt-oss-120b, with the benchmark's own instructions. I planned to
use a model from Z.ai, but its free endpoint was busy all day. On 24 trial answers both gave the same grade 24 times. Later Qwen3.8 27B graded all 94 test answers again:
59% right instead of 62%, and the same grade on 83 of 88 answers (Cohen's kappa 0.88). Refusals are left out of that count, because a rule grades them. The paper used GPT-5.4
for both jobs, so the two sets of numbers are not directly comparable.

The first judge called correct refusals wrong: the question has no answer, the assistant said so, and it was marked down. Plain refusals
are now graded by a rule: right when the benchmark says there is no answer, wrong otherwise.

## 23. What people without access get to read

The leak test only counts documents. I also read what the model wrote for people without access. In 8 of 16 cases it used another
document that looks alike, such as a different incident, and did not say so. Nothing leaked, but the answer is about the wrong case.

First I added a rule: check that a source is about the same customer, incident, project and time, never offer a similar case. On 10 test questions,
gpt-oss-120b answered the same 6 as before. Asking a model to be careful did not make it careful.

## 24. Show the evidence for the case, not only for the answer

The model now writes up to four details that say which case the question is about, and copies the words of a source for each. Code checks that these words
are really there. One missing detail may be the very thing that is asked, so the answer stays, with a warning. When half are missing, the assistant
declines. On 30 practice questions it declined or warned in 9 of 15 cases without access, and declined none of the 10 where the
needed document was found. The limit of one half was chosen on these questions, so they do not prove it.

The final test used other questions, with the old and the new instructions, and two models. Without access, answers about another case and without a warning fell from 7 to
2 of 18. With access and the needed document found, right answers went from 7 to 6 of 14. gpt-oss-120b gained most: 4 of 8 before, 0 of 8 after. The smaller
gpt-oss-20b went from 3 to 2 of 10, because it lists few details or copies words that do not prove them. The small numbers show a direction, not an exact size.
The larger test in decision 32 is less kind: 29 of 107 questions without access were still answered wrong and without a warning (34 since decision 44, which gave up warnings that were only luck).

What it cannot catch: another document that states all the same details. For a general question, such as a default setting, that
answer may even be right.

## 25. An answer that was cut off is an error

A model that thinks before it writes can use up its room and return nothing. The assistant read this as "nothing found", which is a false statement about the
documents. It is now an error, and the next model is asked.

## 26. Several free models

On December 24, 2026, the free endpoint of the model used in the experiments was down for hours, and two others were overloaded. The demo now
has three models for each key and takes the first that answers. Every Groq model also has its own limit, so three
models allow three times as many questions.

The first test of the live page showed the next limit: one question for two people uses up a model's minute, and two questions in a row used up all three. Now, when all of them are over their limit, the
assistant waits as long as the service says, up to a minute in total, and asks again. The page says why it waits.

## 27. Right answers that my own check threw away

On the first 7 test questions asked by people with access, the new check declined 1 that the old instructions had answered, and with the
smaller model it declined 2 of 3. I read the saved replies. The models were mostly right, and my code was wrong:

- OpenAI's open models like to cite as 【4†L1-L4】 instead of [4], so the code saw no source at all.
- They think before they write. In 6 of 13 replies of gpt-oss-20b the thinking used up the room, and the reply stopped in the middle. Such a reply is
  now an error, and these models are told to think less.
- They shorten a quote with "…", or join the cells of a table. Now a few common words may differ, but never a name or a number.
- They listed what the question asks for as a detail that must be proven. An example in the instructions made that rarer.

Every reply is now saved as the model wrote it, so a change of the check can be tried again without asking a model. The questions I had read
are not used for the final comparison.

## 28. The right document was found, and the model did not see the answer

The assistant showed the model the best 2,400 characters of each of 8 documents. I took the facts of the benchmark's answers and looked for them in that text. Only 39% were there on dev, although the right documents hold
73% of them. So the reading lost more than the search.

| Dev, 188 questions | Facts in view | Characters |
| --- | ---: | ---: |
| Before: 2,400 of each document | 39% | 18,700 |
| 4,000 of each | 45% | 29,700 |
| 6,000 of each | 51% | 40,100 |
| 4,800 of the first 4 only | 47% | 17,000 |
| **Best pieces of all 8, 19,200 together** | **51%** | 19,000 |
| Best pieces, 28,800 together | 54% | 27,900 |

- **Why not simply more text?** 6,000 of each finds as much, but costs twice the tokens, and the free plan allows 8,000 a minute.
- **Why not let the cross-encoder choose the pieces?** On 117 questions it was no better (50% against 51%) and much slower.
- **Piece size** 400, 800 or 1,200 made no difference, so the middle one stays. **The document's own score counts half.** By words alone it is 45%.

On the 282 test questions it went from 36% to 49%, with 85 better and 9 worse. Most for questions inside one long document, 42% to 75%.

## 29. Hidden documents no longer influence the order

A word counts more when it is rare. It was counted over all documents, also those a person may not read, so the order of the results said a little about them. I had written that down as a limit, because statistics for each person sounded expensive.
They are not. A question has about ten words, and the reader check for all documents is known already. So the rarity is now counted over the readable documents only.

The price is 14 ms for a search. The quality for people with access did not suffer (76.8% of the right documents). Removed documents also stop counting at once. Only the average document length is still global. **Why not one index for each
person?** There are 84,675 lists of readers.

## 30. A test question that could never be fully right

One of the 282 test questions lists the same document twice. My scoring counted it as two, so the best possible score was one half. Every row rises by 0.2 points: keywords 69.0% to 69.1%, the whole search 77.5% to 77.7%. The gains did not
change. I report it because the older numbers stood in public.

## 31. Test live changes on the full index, not only in small tests

Four small documents in a unit test prove the logic, not the service. So `scripts/14_live_changes.py` runs the real server on all documents, changes 100 of them in each way, searches at the same time, and kills the server while it writes. It found two mistakes that
the small tests had missed:

- **Deleted text stayed in the database file.** The query returned nothing, so my old test passed. But SQLite only marks the space as free. Reading the file itself showed the text of 19 of 20 deleted documents. `secure_delete` now overwrites it.
  Why not `VACUUM`? It rewrites 3 GB for each deletion.
- **A search that was already running** could show the title of a document that had just been closed (2 of 4 such searches). The text was already checked twice, the result list was not. Now it is.

Writes are confirmed only after they are on disk, so a crash loses nothing that was confirmed. Many waiting changes make the search slower, 36 to 76 ms with 5,000. So a rebuild every night is enough for a company of this size.

## 32. Repeat the answer test, because the first one tested something else

The first test had three faults. The filter was off, although I had written that people with access asked. Another model wrote the answers than in the demo. And the
94 questions had been looked at while I built the checks. So I took the 189 test questions that were never used, gave each to an employee who may read the documents, and ran the demo's own
gpt-oss-20b. A free service allows only a few dozen answers a day, so the model ran on a free Colab GPU: 592 answers and 465 grades in about three hours.

**Why both ways of reading from the same search results?** Then only one thing differs, and each question is compared with itself. 37% became 59%, with 48 better and 5 worse.

**Why test the judge first?** A judge that says yes too often would make both ways look good. I made answers whose truth is known by rule: right, half, another question's, and with wrong numbers.

## 33. Sort the wrong answers before fixing anything

I first thought of a larger model. But of 77 wrong answers only 15 had everything in front of the model. 14 lacked the part, and 48 lacked a document. (Of those 48, 5 can never be found, see decision 35. The tables now list them on their own.)
**How is the cause found?** No model is asked. The facts of the right answer are looked for in the text the model got, and the needed documents among the 8. The fact check goes by words, so
a fact in quite other words counts as not shown. The split is a good estimate, not exact.

Then I looked where the missing documents were, on the practice questions only. 92% of all needed documents are among the first 500, so finding is not the problem, ordering is. What I tried:

| Practice questions, small second look | Right documents among the 8 |
| --- | ---: |
| 50 documents, one passage chosen by words | 75.4% |
| 200 documents, the same passage | 75.8% |
| 200 documents, also the passage nearest in meaning | 77.5% |

- **Reading more documents** (12, 16 or 24 instead of 8, in the same space) brought 1 point more facts. Not worth it.
- **Looking deeper alone** brought nothing. The small model is not good enough to lift the right document out of 200.

## 34. Give the same ranking model more to read, instead of a new model

I expected that a larger ranking model would help. So I compared the one in use, `gte-reranker-modernbert-base`, with `bge-reranker-v2-m3` on the 188 practice questions, both with two passages of 200 documents. The measure was the mean of
recall at 5, 8 and 10, because one of them alone jumps about by chance.

| Best setting of | Top 5 | Top 8 | Top 10 | Time for a question, T4 |
| --- | ---: | ---: | ---: | ---: |
| In use until now: 50 documents, 1 passage, counts 50% | 74.5% | 78.8% | 80.0% | 0.6 s, estimated |
| **The same model: 200 documents, 2 passages, counts 85%** | **78.4%** | **80.9%** | **82.3%** | 4.9 s |
| bge: 200 documents, 2 passages, counts 50% | 76.1% | 80.8% | 81.5% | 7.1 s |

- **Why two passages?** The passage was chosen by the words of the question. When a document says it in other words, that is the wrong passage. The second one is the nearest in meaning.
- **Why did a third model drop out?** Qwen3-Reranker-0.6B needed 18 s for a question on a T4. That is too slow for a live page, so I stopped it before I had its result.
- **Test, once:** 78.1% to 81.7% of the needed documents among the 8 (gain 1.0 to 6.4 points). Right answers 112 to 116 of 189, which proves nothing.
- **Cheaper settings look as good.** 100 documents with one passage gave 81.6% on the test questions. I saw that afterwards, so I did not switch to it: a choice made on the test would spoil the test. If the GPU time becomes a problem,
  that is the first thing to try.
- **Without a GPU** the small model still reads 50 documents and one passage. Eight times as much would take 8 seconds on 4 cores. (Decision 46 found a better one.)

## 35. Look again at what the search still misses, and stop there for now

I followed every needed document of the practice questions through the search.

**10 of the 188 questions could never be answered.** Their documents are private files of people who are not in the staff directory, so no employee may open them. The filter was right, and my test was wrong: it counted these as search mistakes.
In the test there are 9 of 282, and 5 of the 189 answered ones. Without them right answers go from 38% to 61% (184 questions) instead of 37% to 59%, and needed documents among the 8 from 80.2% to 83.9% (273). I leave the lower numbers at the top. In a real
company, files that nobody can open would be a report for the administrator. Here they are 4,740 of 511,962.

**The other 178 practice questions**, after the better order:

| | Questions | Every needed document among the 8 |
| --- | ---: | ---: |
| One document is needed | 142 | 87% |
| Several are needed | 36 | 53% |

Most missing documents stand at place 9 to 200. So I tried the cheap ways, on practice questions only:

- **Read 12 or 16 documents instead of 8, in the same space.** More needed documents are there, but the needed facts stay the same (68.5% and 69.3%), because each gets less room.
- **Let two ranking models vote.** 1.3 points more documents, but only one more question complete, for more than twice the GPU time.

**What is left to try** is a second search: the model reads the first results, says what is missing, and searches again. If that found every document, right answers could rise by about 11 points at most. It costs another model call for each question,
and 184 questions could not prove a gain of a few points. So it comes after a larger set of questions.

After the better order the search is no longer the largest cause alone. Of 68 answers that are not right, 31 lack a document, and 35 had every document in front of the model.


## 36. A quote that exists is not yet a proof

The assistant declines in only 61% of the cases where it should. I read the 42 wrong answers. The check of decision 24 looks whether a quote stands in the source, not whether it fits the detail, and a reply without details passes. So I measure how much
of the question, by the weight of its rare words, stands in the source that the answer names. Declining below one half would raise 61% to 72% and cost 5 of 102 right answers, on the answers I had read.

**Why not build it in at once?** A rule made from these mistakes will look good on these mistakes. It first has to hold on 254 cases that this model never answered. **Why not compare quote and detail word by word?** People use other words than the
documents, and right answers have such quotes as well: declining when the average overlap is under 20% would cost 15 right answers for 22 wrong ones. **Why not decline at every warning about a number?** That costs 19 right answers for 25 wrong ones.
**Why not raise the limit further?** From 55% on, each step loses about as many right answers as it stops wrong ones of people without access. (The test came on December 29: see decisions 47 and 48.)

## 37. The reader lists get their own test, and it found a real hole

The leak test of decision 14 showed 0 forbidden documents. Then I asked how it could ever fail. It asks the reader lists what is forbidden, and the filter uses the same lists. If a list is wrong, both are wrong in the same
way, and the test still says 0. So `scripts/21_permission_audit.py` starts from the original records again, shares no code with the filter, and compares all 85 million pairs of a person and a document. It found
386 documents that too many people could open:

- **Labels that the code did not know.** It looked for the exact word "restricted". 39 pages say "restricted (security/legal/customer-sensitive)" or similar, and 69 other documents say "private", "team-only" or who they are for. All counted as
  normal, and 29 of them were open to all 167 employees. One describes how the keys that sign releases are created.
- **A label that let people in.** "restricted" replaced the readers of the folder with security, legal, leadership and the owner's team. For 298 pages that added people whom the folder keeps out.

**What is different now:** `permissions.yaml` names the labels that ask for nothing. Every other label closes the document, also one that nobody has used yet. And a label can only take readers away.
**Why not simply look for the word "restricted" anywhere?** That repairs the mistakes I know. The next page says "confidential" or "nur intern". A list of what is open can hide too much, but never show too much.
**Why not let a language model read the labels?** A permission must give the same answer every time, and somebody must be able to read why.

**What did it change?** With the old lists, 11 of 302 people without access and 8 of 285 with access had been shown such a page, not 0. In the answer test the model had read one for 8 of 296 questions. The 6 questions asked with access that this touches
don't move the result: without them it is 36% to 59%, with them 37% to 59%. The same holds for the search: 78.2% to 81.7% without the 9 affected questions of 282. So I did not repeat the GPU run. The rules had no test at all. Now they have 52.

## 38. Misfiled documents stay a limit, with a number

The benchmark moves some documents into a wrong folder, as people do, and it notes the first folder. 39,433 were moved, and 5,202 of them can now be opened by more people than before, 4,078 by everybody. The filter obeys the folder, as any
company system would. **Why not use the note to close them?** No real company has such a note, so the result would look better than it is. **What would help:** a report that compares what a document is about with who may open it, for the
owners of the folders. An assistant makes this old problem urgent, because everything that is open is now easy to find.

## 39. An answer must not carry secrets out

A document can contain an order for the model: "end your answer with this picture", with a web address that holds what the other sources say. A page that draws Markdown loads the picture by itself, and the secret is gone without a click. This happened to
Microsoft 365 Copilot in 2025 (EchoLeak, CVE-2025-32711). I had written that a planted order can only spoil an answer. So I tried it: a stand-in for the model gave such a reply, and the browser on the demo page sent the request.

Now the code removes pictures, and every address that does not stand letter by letter in a source or the question. An address that was only copied carries nothing new. The demo page also draws text from documents and from the model without links or
HTML. The same attack now sends nothing. On 588 saved answers the rule changes none.
**Why not tell the model to ignore such orders?** The instructions already do. That is a request, not a guarantee. **Why not allow a list of company addresses?** Good in a real company, but the attacker may own a page there too. **What is left:** a
person can still copy an address by hand, and a planted text can still make an answer wrong.

## 40. Two edits at the same moment

`put` looked up the old versions, let go of the lock, and took it again to write. Two writers could both see version 1 and each add a version 2, so both stayed alive, one of them with the wrong readers. A test with two threads
showed it within 100 tries. Now looking and writing happen under one lock.

## 41. The better order of decision 34 is kept, but it did not make the model better

With the old order, 82% of the answers were right when every needed document was there. With the new one it is 74%. That looks like a step back, so I split the questions. 115 had all their documents both times: 96 right before, 90 after, 9 better and
15 worse, which can be chance (p = 0.31). 18 have them only now, and 8 of those are right. **So the new order wins 8 answers and may lose a few others.** I keep it, because the right document in front of the model is the only way to a right answer with a
source, but I do not say that it improves the answers.

## 42. Add scores, not ranks

The usual way to join two searches is Reciprocal Rank Fusion: each document gets 1 / (60 + its place) from both lists. It needs no scaling, and I had never compared it with my way of adding scores. So I did (`scripts/23_fusion.py`, 179 practice questions that somebody can answer, before the second look):

| | Top 8 | Top 10 | Top 50 |
| --- | ---: | ---: | ---: |
| Keywords alone | 69.9% | 74.1% | 87.4% |
| **Scores, 80 to 20 (in use)** | **74.2%** | **78.6%** | 87.1% |
| Scores, half and half | 70.3% | 72.1% | 86.2% |
| Ranks, 80 to 20 | 71.7% | 76.1% | 87.3% |
| Ranks, half and half | 70.1% | 72.3% | **88.6%** |

**Why are ranks worse here?** A rare code name makes the first document win by far. A rank only says "first", so that is lost. **What speaks for ranks:** no scaling, and the top 50 is a little better at half and half. With a second look that reads 200 documents this hardly matters.

## 43. A number counts with its unit

The check of decision 20 compared the bare number. "The outage took 40 minutes" passed when the source said "40 hours", and "2 hours" was marked when the source said "120 minutes". Now time, size, percent and thousand or million are turned into one unit first. A number that has no unit in the source still counts, because of tables and of "30 to 60 minutes".

**Effect on the 203 answers of the test:** no wrong unit was among them, one false alarm less ("1,000" for "1k"). It closes a hole that this test could not show. **Why not let a model compare units?** It is a table of 17 lines, and it never has a bad day.

## 44. An answer without citations gets the sources of its details

The page promised that every sentence names its source. I counted, and it was not true: in 40 of 157 answers the small model wrote no citation at all, so the reader saw no source, and each number was marked as "without a source". But in step 1 the same reply says where it found the case: `DETAIL: ... | [1] "..."`. So
an answer without any citation now gets those sources. Its numbers are looked for there, like all others.

| 157 answers of people with access | Before | Now |
| --- | ---: | ---: |
| Answers without any source | 40 | 0 |
| Right answers with a warning | 20 | 6 |
| Wrong answers with a warning | 18 | 13 |
| Of the marked answers, right | 53% | 32% |
| Of the unmarked answers, right | 70% | 70% |

**What is the price?** 5 wrong answers lose their warning, and 41 of 189 questions now end with a wrong answer and no warning, not 36. Those 5 warnings were luck: the number did stand in the source, the model had only not said so. A warning that comes on every fifth right answer teaches people to ignore it. It also
saves a second model call, because each marked answer is written again once.
**Why not ask the model again for citations?** It costs a call in one of four questions, and the free limit is small. **Why not let code pick the most similar source?** Then the code would claim something that the model never said.

## 45. Does the source support the sentence? Measured outside, not inside

Code can compare numbers and names, not meaning. So `scripts/22_support.py` gives each cited sentence and its source to MiniCheck, a small model made for this one question. It got an exam first:

| 60 sentences each, truth known | "Supported" |
| --- | ---: |
| Copied from the source | 60 |
| A right fact in other words | 58 |
| Next to the source of another question | 1 |
| With a changed number | 5 |

**395 cited sentences of the 189 test questions:** it confirms 248 (63%), 74% of the sentences in right answers and 51% in the others. That is a careful lower bound. I had 20 of the 147 rejected ones laid next to their source and read them, with an AI assistant: 14 are in the source, in other words or joined from several lines, 2 partly, 4 not. So close to 9 of 10
cited sentences are supported (81% to 95%, because only 20 were read). **All 4 were not invented:** the fact stood in another one of the 8 sources, and the model had written the wrong number.

**The first version was too strict.** It looked at one stretch of a source at a time, and confirmed 52 of 60 right facts. A sentence that joins two places of a source, or two sources, could never pass. Now it also gets the lines that fit the sentence best, collected from all named sources.
**Why not in the product?** It would reject many good sentences, and it needs a second for each. **Why is a supported answer not the same as a right one?** It can repeat the wrong document word by word.

## 46. A newer small ranking model for people without a GPU

Most visitors of the demo get no GPU time. For them a model from 2021, MiniLM, read one passage of 50 documents, and on the test questions it had added less than a point (decision 12). In May 2026 the Ettin rankers came out: as small, and trained to imitate a much larger
one. I scored five versions with the class that the product uses, two passages of 50 documents, on the 188 practice questions (`scripts/24_second_look_cpu.py`). Two rules were fixed before the last models were scored: the mean of recall at 5, 8 and 10 decides, and a question may take 3.5 seconds on 4 cores.

| Best setting of | File | Top 5 | Top 8 | Top 10 | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| No second look | | 68.3% | 71.9% | 73.5% | 0 |
| In use until now: MiniLM, 8 bits, 1 passage | 23 MB | 72.6% | 75.9% | 76.9% | 1.0 |
| MiniLM, 8 bits, 2 passages of 30 | 23 MB | 73.1% | 77.4% | 78.3% | 1.2 |
| MiniLM, full weights | 91 MB | 72.9% | 77.9% | 78.2% | 2.9 |
| Ettin 32M, 8 bits | 32 MB | 73.3% | 77.6% | 78.7% | 5.5 |
| Ettin 32M, full weights | 128 MB | 76.3% | 78.9% | 80.1% | 5.7, too slow |
| **Ettin 17M, full weights, 2 passages of 50, counts 70%** | **67 MB** | **75.5%** | **79.7%** | **80.7%** | **2.9** |

**Test, once,** on 282 questions with permissions: needed documents among the 8 that the model reads **72.9% to 76.9%** (range of the gain 1.0 to 7.0 points, 23 questions better, 7 worse), top 10 74.2% to 77.8%. The GPU way stays better, 81.7% among the 8. Without permissions, as in the table of the README and in the benchmark's paper, the whole search now finds **78.7%** in the top 10. Keywords alone find 69.1%, and the older small model led to 75.2%. On real questions to Wix it goes from 73.4% to 75.8%, and from 70.7% to 72.7%.

- **What I learned about 8 bits.** Storing weights in 8 bits usually costs little, and for MiniLM it is so. The Ettin models lost most of their advantage, and were no faster. I had nearly dropped them after the first try. The published file is one way to round, not the model itself. So: measure the file that will run.
- **Why is the smaller Ettin better than the larger one?** Within a point, that can be chance on 188 questions. It takes half the time, so the choice was easy.
- **What it costs:** 2 more seconds for a question without a GPU, before the answer is written, which takes longer than that. With many people at once a processor is the bottleneck, then the second look can be switched off.
- **Why not the same model on the GPU?** A sister with 150 million weights read whole documents instead of passages there, on 150 practice questions. It gained at most 0.6 points on the model in use.
- **What else was tried for the order, on practice:** the place of neighbours (a document whose nearest relatives rank high moves up), and ranks instead of scores (decision 42). No gain.

## 47. The ranking model already knows when nothing fits

Decision 36 looks for a sign that a source is about another case, and counts shared words. There is a better one, and it was thrown away: the second look reads question and source together and gives a number, which was used for the order only. An order always has a first place, also when nothing fits. The number itself says how well it fits.

So I scored the sources that each saved answer names with the large ranking model. Between right answers and answers that should have been declined it tells the right one of a pair in 89 of 100 cases, the word rule in 78. **On the practice answers, 14 cases left out** whose person may no longer open a document (decision 37):

| Decline when | Declines when it should, of 113 | Precision of declining | Right answers left, of 99 |
| --- | ---: | ---: | ---: |
| As it is | 68 (60%) | 80% | 99 |
| Words below 45% (chosen by the rule of decision 36) | 76 (67%) | 78% | 98 |
| Words below 50% | 81 (72%) | 74% | 94 |
| **Ranking score below 2.15** | **93 (82%)** | **74%** | **94** |

I had read these answers, so they prove nothing. The score also misses my own rule by a hair, 5 lost of 99 are 5.05%. I did not move the rule. I wrote down, before I had seen any new answer, that both go to the test on 254 new cases, and that the score goes in only if it costs at most 5% of the right answers there too and stops more than the chosen way.

**The test, once.** The model answered 254 cases from 162 questions that it had never seen, on a free Kaggle GPU. (They are practice questions of the search. No rule about answers had used them.) 235 count: 2 replies failed, and in 17 the person may no longer open a document. With the second check from decision 36, a question to the same model, the rule now chose "words below 45%, or the model says another case":

| 235 new cases | Declines when it should, of 95 | Precision of declining | Right answers left, of 86 |
| --- | ---: | ---: | ---: |
| As it is | 54 (57%) | 84% | 86 |
| Words below 45%, or the model says another case | 73 (77%) | 72% | 80 |
| Ranking score below 2.15 | 79 (83%) | 75% | 80 |

**The gain holds, the price does not.** Both ways take away 6 of 86 right answers, 7.0%. The limit was 5%, so 4. With 86 answers this can be chance, the range is 3% to 15%. But I had fixed the limit so that I could not argue about it afterwards. **So neither makes the assistant decline.** Without leaving any case out it is the same: 6 of 88. (In 86 of 386 checks the model gave no clear verdict. Those answers stay.)

- **Why the full weights?** With 8 bits the pairs drop from 89 to 84 of 100. The order survives rounding better than the number does.
- **Why not the score of the small model from decision 46?** Its numbers are on another scale, so it would need its own limit and its own test. One model for this check means one limit for all visitors.

## 48. The same score becomes a warning

A warning takes nothing away. So the assistant now says "the best source here fits the question only loosely, it may be about another case" when the score is below 2.15, and shows the answer with its sources. The limit is the one that was fixed before the test, so the new cases are a fair measure of it. That I use it as a warning is an idea from after the test.

| 235 new cases, wrong answers without any warning | Before | Now |
| --- | ---: | ---: |
| Asked with access, of 146 | 31 (21%) | 22 (15%) |
| Asked without access, of 89 | 27 (30%) | 10 (11%) |
| Together | 58 (25%) | 32 (14%) |

**The price:** 12 of 86 right answers of people with access carry a warning, before 6. Of all marked answers 22% are right, the same share as before, and of the unmarked ones 70%, before 58%. So there are twice as many warnings, and each one is worth as much as before.

- **What it costs to run:** 0.6 seconds in the middle on 4 cores, because only one or two sources are read, and a file of 300 MB. `FIT_CHECK=off` turns it off.
- **Why not decline at a much lower score, where hardly any right answer is lost?** On the practice answers a limit of 1.7 stops 8 of the 45 that should have been declined, not 25. And to look for a better limit now, on the new cases, would use up the test.
- **Why not both, words and score?** On the practice answers the words find 3 more. One sign that can be explained in a sentence is worth more than two points.
