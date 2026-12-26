# Decision log

Each entry says what was decided, what was tried, and what the numbers said. "Dev" means the 188 questions used
for choices. The other 282 were used once, at the end.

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
the owner of each file, the folder, the channel, and pages marked "restricted". They give 84,632 different lists of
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

The large model is better, 81.5% on dev. On test it adds 3.2 points (range 0.8 to 5.9) and lifts the whole search from 69.0% to 77.5%. But it takes
about 10 seconds on a CPU. So the online demo uses it on a
GPU, and a laptop uses the small one, about one second.

## 14. Filter before choosing

Three ways were compared, on 302 questions asked by an employee without access to the answer and 285 asked by one with access. Without
permissions, 97.4% of the people without access were shown something forbidden. Removing forbidden results from
the best 10 leaks nothing but leaves 7.6 results. Filtering first leaks nothing, always fills the list, and finds slightly more for people
with access (76.4% against 73.0%), because hidden documents no longer take up places.

## 15. Do not reveal that something is hidden

"You may not open this" tells a person that it exists. The assistant says that it found nothing the person can open. The
API returns no scores either: the rarity of words is counted over all documents, so exact scores could hint at
hidden ones.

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
