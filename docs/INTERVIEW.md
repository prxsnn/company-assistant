# Interview guide

Every number here comes from `results/`. Say only what you can defend. If somebody asks how it was built: "I built it with an AI assistant, and I can explain every decision." Then show one.

| Part | What | Time |
| --- | --- | --- |
| 1 | The project in 2 minutes, and one picture | 15 min |
| 2 | Evaluation questions. Interviewers ask these first | 90 min |
| 3 | The failure story | 15 min |
| 4 | Permissions and security | 45 min |
| 5 | Search and answers | 60 min |
| 6 | The rest of a typical question list, in short | 60 min |
| 7 | Basics | 30 min |
| 8 | Numbers to know, and sentences to avoid | 15 min |

Cover the answer, say yours out loud, then compare. "Push" is what comes next.

---

## 1. The project in 2 minutes

**The picture in your head:** a library with half a million folders and a doorman. Each employee has a different set of keys. The assistant fetches only folders that *your* keys open, reads the best pages, and shows where each sentence comes from.

> Companies want an assistant that knows all their documents. Then the intern asks what the CTO earns. So many pilots stop there: the search is good, but nobody can promise who sees what.
>
> I built one over 512,000 documents of a simulated company, with 167 employees. The main idea is *when* to filter. Most systems search first and then remove what you may not see. I first remove everything you may not open, and search in the rest. That takes 3 milliseconds. So a
> forbidden text never reaches the model, and what the model doesn't know, it can't tell.
>
> The search has three steps: keywords, because company questions are full of names and codes. Then meaning. Then a model that reads the question and the passage together. On questions I kept aside it finds 79% of the right documents in the top 10, keyword search alone 69%.
>
> Then I looked at the answers. Only 37% were right. The surprise was the reason: the right document was often found, but the model never saw the right part of it. I changed how the space is shared between documents, and it went to 59%. For scale: the best system in the benchmark's paper gets
> 69% with GPT-5.4. I use a 20-billion-parameter open model, and with permissions on.
>
> And I tested my own test. My leak test said zero. A second, independent check found 386 documents that were too open. That is the part I learned most from.

**Draw this while you speak:**

```mermaid
flowchart LR
    Q[Question<br/>+ who asks] --> F[Only documents<br/>this person may open]
    F --> S[Search<br/>500, then 200, then 8]
    S --> R[Best pieces<br/>of the 8]
    R --> M[Model writes<br/>with sources]
    M --> C[Code checks numbers,<br/>names and addresses]
    C --> A[Answer, warning,<br/>or nothing found]
```

**30 seconds:** say the first two paragraphs. **Walk one question through**, if they ask: Marissa and Noah both ask about an extra hire under the hiring freeze. Marissa may open 374,188 documents, Noah 293,062. The answer is in an email. Marissa is on it, so it is in her 8. Noah is not, so it is
not in his, and nothing tells him that it exists.

---

## 2. Evaluation

**The picture:** a water pipe with four joints. Water can leak at each one, so you put a meter at each joint, not one at the end.

```mermaid
flowchart LR
    A[1 Allowed?<br/>0 of 303 leaks] --> B[2 Found?<br/>79% in the top 10] --> C[3 Shown?<br/>49% of the facts] --> D[4 Right?<br/>59% of answers]
```

### How did you evaluate it?

At four places, each with its own number: is something forbidden shown, is the right document found, does the needed text reach the model, is the answer right. One number at the end would tell me *that* it fails, not *where*. The 500 questions come with the right documents and the facts of the right answer. 200 were for
practice, 300 for the test. Every setting was chosen on practice.

*Push: did you touch the test set more than once?* Yes, six times, once for each new part, never to choose a setting. One honest weak point: I sorted wrong *test* answers by cause and that told me where to work next. The settings still came from practice questions. The clean way is a new set after each round.

### How do you know your test can catch an error?

At first it could not. See the failure story in part 3. Now a second program with its own code checks the lists, and I check the judge on answers whose truth I know. **The rule: before you trust a test, show that it can say no.**

### Your answers are only 59% right. Why should I be impressed?

Don't defend the number, explain it. "When every needed document was found, 82% were right. When one was missing, 7%. So the model is mostly fine, the search decides. And it doesn't invent much from memory, or the 7% would be higher."

| 77 wrong answers | Count | What it means |
| --- | ---: | --- |
| Needed document ranked too low | 43 | Search |
| Found, but the needed part was not shown | 14 | Reading |
| Everything was there, model wrong or declined | 15 | Model |
| No employee may open the document | 5 | Nobody could answer this |

*Push: would you ship it?* As a search assistant that shows its sources, to a pilot group. Not as something that acts alone: on 146 new questions 22 got a wrong answer without any warning, about one in seven. Before the newest warning it was one in five.

*Push: what did others reach?* The paper's three systems get 69%, 61% and 51% with GPT-5.4, without permissions. Another judge and other questions, so only a rough comparison.

### A language model graded the answers. Why believe it?

Because I gave the judge an exam first: 89 answers whose truth I knew by construction. It accepted 22 of 24 right ones and 0 of 41 false ones. It is a little too kind to half answers, 3 of 24. Then a second judge from another company graded 207 real answers. Same grade in 91%, kappa 0.82.

*Push: what is kappa?* Agreement without luck. Two judges who say "right" 57% of the time agree about half the time by chance alone. 0 means only chance, 1 means always the same.

*Push: did a human check?* Only a part so far. Be honest: "I am grading a sample of 50 by hand." Don't give a number before it is finished.

### How do you know that 37% to 59% isn't luck?

The same questions were answered before and after, from the same search results. 48 got better, 5 got worse. **Think of a coin:** if the change did nothing, better and worse would be like heads and tails. 48 heads out of 53 throws doesn't happen by chance. The range of the gain is 16 to 30 points.

*Push: and your last change, 59% to 61%?* Not proven. 21 better, 17 worse, that is a normal coin. I say so in the README. To prove 2 points I would need thousands of questions.

*Push: why keep it?* The search gain is proven: needed documents in front of the model 78% to 82%, 17 questions better and 5 worse. But with every document found, right answers went from 82% to 74%. I split it: on the 115 questions that had all documents both times it was 96 and then 90 right, which can be chance. The newly found ones
are harder, 8 of 18.

### Why recall and not precision, MRR or nDCG?

The model reads all 8 documents. A useless one costs a little space. A missing one makes the answer impossible. So "did we get it at all" matters most. Afterwards I also calculated the others: MRR 0.75 to 0.81, nDCG 0.73 to 0.79. They tell the same story.

*Push: your precision is 14%.* Most questions need one document out of 8, so 20% is the best anyone could reach.

*Push: what would you do differently?* Recall at 8 as the headline, because the model reads 8, not 10.

### Is there leakage between practice and test?

3 of 282 test questions share a document with a practice question. Without them the result is 78.9% instead of 78.7%. No two questions are near copies. And nothing was trained, only settings were chosen.

*Push: the language model may know this benchmark.* I can't rule it out. But when a document is missing, only 7% are right. A model that knew the answers would do better.

### When should it say "I don't know", and does it?

This is the weakest part, so say it before they find it. It should have declined 121 times and did 74 times, 61%. When it declines, it is right to in 80%. On 235 new cases it was 57% and 84%.

**Why:** the model must copy a quote for each detail of the question. My code checks that the quote *exists*, not that it *fits*. Example: the question is about repeated heartbeat frames. The model "proves" it with the words "duplicate tokens billed", which really stand in a document, about another incident.

*Push: did you fix it?* Half. My ranking model reads question and source together and gives a number. I had used it only for the order. But an order always has a first place, also when nothing fits. The number says how well it fits. I wrote down a limit and a price before the test: it may cost at most 5% of the right answers. Then I ran 254 new cases, once.

| New cases | Declines when it should | Right answers lost |
| --- | ---: | ---: |
| Before | 57% | 0 |
| With the limit | 83% | 6 of 86, 7% |

It worked, and it was too expensive by my own rule. So it doesn't decline. It shows a warning: "the best source fits the question only loosely". A warning takes nothing away. Wrong answers without any warning fell from 58 to 32 of 235.

*Push: 7% or 5%, isn't that chance?* It can be, with 86 answers. But a limit that I move after I have seen the result is not a limit.

*Push: then isn't the warning also an idea from after the test?* Yes, and I say so. The number behind it was fixed before, so its result is fair. The price is that 12 of 86 right answers carry a warning, before 6.

### Why not Ragas or DeepEval?

They are ready-made questions to a judge model. I needed the benchmark's own rules, so that numbers can be compared, and a judge that I had tested. The ideas are the same: context recall is my search and "facts in view", answer correctness is the judge. Faithfulness I measured with MiniCheck, a model made for it, after an exam. See part 6.

### The company is simulated. Why should I care?

Real company chats are never published. So I ran the same search, unchanged, on 400 real customer questions to Wix: 61% to 76% and 56% to 73%. The permissions could only be tested on the simulation.

### How would you evaluate it once people use it?

- Every week a random sample of 50 answers, graded by people who know the topic.
- A button "wrong answer". Each click becomes a test question.
- Watch the share of declined answers and of warnings. A jump means that something changed in the data.
- Every night the reader lists against the source systems.
- A new version answers the old questions first. It goes live only if no group gets worse.

---

## 3. The failure story

Tell this one when they ask "what went wrong?" or "what did you learn?". It takes a minute.

> **My leak test said zero. It could not have said anything else.**
>
> I asked 302 questions as employees who may not open the answer. Without a filter 97% saw something forbidden, with it none. I was happy with that.
>
> Then I asked myself how this test could fail. It asks the reader lists what is forbidden. The filter uses the same lists. It is like asking a doorman whether he let in anybody who is not on his list. Of course not. But is the list right?
>
> So I wrote a second program that works out the readers again from the original records, with no shared code, and compared all 85 million pairs of a person and a document. It found 386 documents that were too open. My code knew the label "restricted". Some pages said "restricted (security/legal)". No match, so they
> counted as normal, and 29 were open to the whole company.
>
> The fix was one idea: turn the question around. Don't list what is closed, list what is open. Every label I don't know closes the document. I checked the old results again: 11 of the 302 people had been shown such a page. The other numbers did not move.
>
> What I took from it: a test that shares its assumptions with the code only confirms them.

*Push: how did it get past your tests?* The search had 77 tests. The rules that make the lists had none. Now they have 52.

*Push: why not search for the word "restricted" anywhere in the label?* That fixes the mistakes I know. The next page says "confidential".

**Second story, if they want one:** a new document about "Project Rocket" could not be found. "Rocket" was in no old document, so its rarity was looked up as missing and became zero. Exactly the newest names were invisible.

---

## 4. Permissions and security

**When do you filter, and why?**

| Way | What happens to an intern who asks about salary bands |
| --- | --- |
| Tell the model to keep secrets | The secret is already in the prompt. A clever question gets it out |
| Search, then remove | The best 10 are all from HR. After removing: nothing left. On average 7.6 of 10 stay |
| **Remove, then search** | The ten best among what the intern may open, such as the public page on how pay works |

**97% without a filter. Isn't that easy to reach?** Yes. An employee may open 59% of the documents, so ten random ones nearly always contain a forbidden one. The stronger number is 74%: so often the very document with the answer was shown.

**Your filter even improved the search?** Careful, that is a trap. I chose people who may open every needed document. For them the filter only removes competitors, so it can hardly lose. The honest claim: it costs nothing.

**How can half a million checks take 3 milliseconds?** Documents share reader lists, there are only 84,675 different ones. Check each list once, then look up the result for each document.

**What if someone loses access in the middle of a question?** It is asked again right before the text is used. I tested it on the full index: 100 times I took access away while 8 people were searching. 284 searches began after a change, none showed the document.

**You made up the permissions.** The people, folders, channels and labels are the benchmark's own. Which department opens which folder is mine, in one file that anybody can read.

**What does your filter not solve?** Wrong folders. 5,202 documents were moved into a folder that more people may open, such as a chat of the people team in an open channel. The filter obeys the folder. An assistant makes this old problem urgent, because everything that is open is now easy to find. A company needs a report for the owners first.

**Can a document trick the assistant?** It can spoil an answer. It can't open other documents, because the model has no way to choose the person or widen the search. But there was a second way out that I had missed:

```mermaid
flowchart LR
    D[Planted document:<br/>end with this picture] --> M[Model writes a picture whose<br/>address contains a secret] --> P[Page loads the picture] --> E[The secret arrives<br/>at the attacker]
```

This happened to Microsoft 365 Copilot in 2025, under the name EchoLeak. I tried it on my demo and the browser sent the request. Now only addresses that stand letter by letter in a source are kept, and the page draws no pictures or links from documents.
*Push: why not tell the model to ignore such orders?* I do. That is a request, not a guarantee.

**Does "I found nothing" leak anything?** "You may not open this" would tell that it exists. So both cases give the same sentence. Even the order of the results once said a little: a word counts more when it is rare, and that was counted over hidden documents too. Now it is counted for each person. Only the average document length is still global.

---

## 5. Search and answers

**Why keywords first? Isn't that old-fashioned?** Company questions are full of names and codes like dp-132-usw, and embeddings blur exactly those. In the benchmark's paper keyword search finds 68%, OpenAI's large embedding model 46%. *Push: did you test a strong embedding model yourself?* No. Only a small static one: 37% alone, against 72%
for keywords on the practice questions. I had no GPU for 2.6 million passages. A transformer does read the best 200, in the last step.

**Why your own BM25 and not Elasticsearch?** The filter needs a score for every document, and it had to run free on one machine. It is about 100 lines. In a company I would use OpenSearch with the same filter. *Push: how do you know that yours is right?* The paper reports 68.4% for BM25 on all questions, mine has 69.1% on the test questions. And a test
compares two separate ways to calculate a score.

**What does each step bring?** On 282 test questions, top 10: keywords 69.1%, meaning 71.7%, extra words 74.4%, second look 78.7%. The whole gain is 9.6 points, range 6.1 to 13.3.

**Not every visitor gets a GPU. What do they get?** A smaller ranking model. The first one was from 2021 and added almost nothing. I compared five versions on practice questions, with a limit of 3.5 seconds, and tested the winner once. Needed documents among the 8 that the model reads: 72.9% to 76.9%, 23 questions better and 7 worse. With a GPU and 200 documents it is 81.7%.
*Push: what surprised you?* The new model looked useless at first. I had taken its 8-bit file, because small means fast. With full weights it was just as fast and clearly better. **Measure the file that will run, not the name of the model.**

**How do you cut documents into pieces?** Twice, for two jobs. *To find:* keywords score whole documents. The meaning step uses passages of 1,200 characters that overlap by 200, so that a sentence on an edge is whole in one of them, and the best passage counts for the document. *To read:* the best 8 documents are cut at line ends into pieces of about 800 characters, and the pieces with the most rare words of the question get the space, 19,200 characters together. Pieces of 400 and 1,200 worked equally well for reading.

**Why was that the biggest gain?** Before, each document got 2,400 characters. A long report was cut off before the answer. In numbers: 36% of the needed facts were in front of the model, then 49%, with the same length of text.

**Why not simply give the model everything?** The 8 whole documents are three times as long and bring only 53% of the facts instead of 49%. More tokens cost more and make it slower.

**Why not a larger model?** I sorted the errors first. Only 15 of 77 wrong answers had everything in front of the model.

**Does every answer name its source?** It does now. I counted, and in 40 of 157 answers the small model had cited nothing. Good numbers were then marked as invented. But the same reply says in its first step where it found the case, so those sources are used now. Right answers with a false warning fell from 20 to 6.
*Push: the price?* 5 wrong answers lost a warning that they had only by luck.

**How do you check an answer?** Code splits it into sentences and looks for every number and technical name in the source that the sentence names. If one is missing, the model gets one chance to repair it. Then it is marked. *Push: so it is true?* No. It proves that the number is not invented. A sentence can copy the right number and draw the wrong conclusion.

**Do you need LangGraph for this?** Not for four steps. It gives me the loop back after a failed check and a trace of each step. Plain functions would do.

**How fast is it, and what does it cost?** The search takes about 47 ms, plus two to three seconds for the second look when there is no GPU. A question needs about 4,500 tokens. The demo runs on free services.

**100 million documents?** OpenSearch on many machines, filter inside the search, same order: filter, then choose. The second look always sees 200, so it doesn't grow.

**What did you try that failed?** Splitting a question into several searches. Comparing all 2.6 million passages. Trusting the cross-encoder alone. A larger ranking model on the GPU, and one that reads whole documents. Letting the model ask for another search: in 158 questions it never did. Each has its numbers in `DECISIONS.md`.

**What is missing?** A second search for questions that need several documents. They are the weakest group: 53% have every document, against 87% when one is enough (practice questions).

---

## 6. The rest of a typical question list, in short

**The number you should offer first:** "0 of 303" does not mean "never". By the rule of three, 0 mistakes in 303 tries still allow a true rate of up to 3 / 303, about 1%. That is why I also check all 85 million pairs of a person and a document against the records. That check has no sample.

### Search

**Write down BM25.** For each word of the question, add up

```text
rarity x  count x 2.2 / (count + 1.2 x (0.25 + 0.75 x length / average length))

rarity = ln(1 + (N - n + 0.5) / (n + 0.5))      N documents, n of them with the word
```

With real numbers: "dp-132-usw" stands in 2 of 511,962 documents, rarity 12.2. "team" stands in 282,103, rarity 0.6. So one code name counts as much as 20 times "team". The count has a ceiling: in a document of average length 1 time gives 1.0, 3 times 1.6, 10 times 2.0, and never more than 2.2.
*Push: and TF-IDF?* The same idea without the ceiling and with a cruder correction for length. A page that repeats a word 100 times wins there.

**Did you add scores or ranks?** Scores. Both are moved to 0 to 1, then 80% keywords and 20% meaning. *Push: why not Reciprocal Rank Fusion?* It adds 1 / (60 + place), so scores of different scales are no problem. But it forgets *how much* better the first one is, and with rare code names that is the most useful part. I compared them on 179 practice questions, top 10:

| | Right documents |
| --- | ---: |
| Keywords alone | 74.1% |
| Ranks, half and half | 72.3% |
| Ranks, 80 to 20 | 76.1% |
| **Scores, 80 to 20** | **78.6%** |

**What is cosine similarity, and why not the distance?** The angle between two vectors: a·b / (|a| |b|). Length plays no role, so a long and a short text about the same thing are close. When all vectors have length 1, as here, both give the same order.

**Do you use a vector database? Explain HNSW.** No. My vectors are only compared for the 500 documents that keywords found. That is exact and takes milliseconds. A vector database helps when meaning must search *everything*.

```mermaid
flowchart TB
    A[Top layer: few points, long jumps] --> B[Middle layer: more points, shorter jumps] --> C[Bottom layer: all points, small steps to the nearest ones]
```

HNSW is a road network: first the motorway, then country roads, then the street. It looks at a few thousand points instead of millions, and misses a few percent of the true neighbours. More links and a wider search find more, and cost memory and time. *Push: and with permissions?* That is the catch. If a person may open 1%, the walk mostly meets forbidden points and comes back with too few. Then the filter has to be part of the walk, or one compares the few allowed documents exactly.

**What is HyDE? Do you use it?** A model writes an invented answer, and one searches with that text, because an answer looks more like a document than a question does. I use a lighter form: up to 10 extra words. *Push: and if the invented text is wrong?* Then it pulls the search to wrong documents. So my extra words count only 20%, the question always stays, and the second look reads the question alone.

**How big should a piece be?** Too small: the number is there, but not what it belongs to. Too large: one hit in a page about ten things, and little room for others. For a PDF with tables: cut at headings, repeat the head of the table above each part, and keep the title and the heading with each piece.

**Relational or vector database?** People, rights and dates are exact questions, so relational. "Something like this" is a vector question. PostgreSQL can do both for a few million rows.

### Permissions

**Who are you, and what may you do?** Two questions. *Authentication:* a signed token says who asks, so nobody can write another name into the request. *Authorization:* the reader lists say what this person may open. The model has a say in neither.

**RBAC, ABAC, lists?** By role ("the people team opens this folder"), by properties ("label is restricted", "country is India"), or person by person. My rules use the first two and are then turned into one list for each document, because a list is quick to check.

**Allowed in the folder, but not this file?** The file wins. A label may only take readers away, never add one.

**Groups inside groups?** The benchmark has none. I would unfold them when the lists are made: all people of the inner groups go into the list. When a group changes, only the lists that contain it are made again.

**Do you cache?** Only the extra search words, and they come from the question alone. Answers are never shared, because two people with the same question may get different ones. If I had to, the key would be the question *plus* the person's rights *plus* the version of the lists.

**An open document repeats something from a closed one. What happens?** It is shown. The filter protects documents, not facts. In my test 5 of 107 people without access to the answer's document still got the right answer, from others that they may open. What one can do: look for passages that stand in a closed *and* an open document, and send the list to the owners.

### Answers

**RAG or fine-tuning?** Fine-tuning teaches a manner, RAG brings facts. For a company the choice is easy: what is trained into a model can't be hidden from the intern, and can't be deleted when a document is.

**Does RAG end hallucinations?** No. On 146 new questions 22 ended with a wrong answer and no warning. Most were not invented. They were true sentences about another case.

**What if two sources disagree?** Each source comes with its date and status, and the model is told to give the newest one and to mention the other. On the 8 test questions of this kind 5 were right. *Push: is the newest always right?* No, it may be a draft. That is why the status is shown.

**Does the source really support the sentence?** In close to 9 of 10 cases. Code checks numbers and names, but not meaning. So I measured meaning outside the product, with MiniCheck, a small model made for this one question. First its exam: it confirmed 58 of 60 right facts and 1 of 60 sentences next to a foreign source. Then it confirmed 248 of 395 cited sentences, 63%. It is strict, so I read 20 of the rejected ones: 14 were in the source after all.
*Push: and the ones that were not?* 4 of the 20. The fact was real, but it stood in another of the 8 sources. The model had written the wrong number, not invented something.
*Push: why is it not in the product?* It would hold back too many good sentences.

**Grounded or correct?** Grounded means that the source says it. Correct means that it is true for *this* question. Asked about the outage at Acme, an answer can copy every word about the outage at Apex: fully grounded, and wrong. In my test 12 of 54 answers that were not right had every single sentence confirmed by the strict checker.

**A number in another unit?** "2 hours" is accepted for "120 minutes", and "40 minutes" is marked when the source says "40 hours". The first version compared only the 40, and I found that hole while I prepared for questions like yours. In 203 saved answers a wrong unit never happened, so it closes a hole and changes no result.

**A number that the model calculated?** 40 + 35 = 75 is marked, because 75 stands nowhere. That is a false alarm on the safe side. Better: the model writes the calculation, and code does it.

**The words of Ragas, in my numbers:**

| Their word | Question | Mine |
| --- | --- | --- |
| Context recall | Is what is needed there? | 79% in the top 10, 49% of the facts shown |
| Context precision | How much of it is useful? | 14%, where 20% is possible |
| Faithfulness | Does the source say it? | 63% confirmed by a strict checker, close to 90% after reading |
| Answer correctness | Is it right? | 59% |
| Answer relevancy | Does it answer the question asked? | Not on its own. A wrong case counts as wrong |

---

## 7. Basics

**RAG.** Search first, then let the model answer from what was found. Fresh and private knowledge without training, and sources to check.

**Bi-encoder and cross-encoder.** The first turns question and document into vectors separately, like comparing two summaries. Fast, because documents are prepared before. The second reads both together, like a person with the question next to the page. Better and slow, so it only sees the best 200.

**Static embeddings.** One fixed vector for each word piece, averaged. "Bank" is always the same. About a thousand times faster than a transformer.

**Recall at 10.** The share of the right documents among the first 10.

**Range of a result.** Draw the questions again 5,000 times, like shuffling and dealing the same cards. The middle 95% of the results is the range.

**Fail closed.** When something is unknown, nobody gets in. An unknown person sees nothing, a document without readers is visible to nobody, an unknown label closes the document.

**ACL and RBAC.** A list of readers on each document, or roles that carry rights. Here folder rules (roles) and named people become one list for each document.

---

## 8. Numbers to know, and sentences to avoid

| | |
| --- | --- |
| Documents, employees, reader lists | 511,962, 167, 84,675 |
| Shown something forbidden, without and with filter | 97.4%, 0 of 303 |
| Documents that were too open, found by the second check | 386, now 0 |
| Right documents in the top 10, 282 test questions | 69.1% to 78.7%, without a GPU |
| Needed facts in front of the model | 36% to 49% |
| Right answers, 189 test questions | 37% to 59% |
| Right when all documents were found, and when one was missing | 82%, 7% |
| Declines when it should | 61%, on new cases 57%, the weakest number |
| Wrong answers without a warning, 235 new cases | 58 to 32 (25% to 14%) |
| Judge: right ones accepted, false ones accepted | 22 of 24, 0 of 41 |

| Don't say | Say |
| --- | --- |
| "It never leaks" | "0 of 303 in the test, and the reader lists are checked against the records" |
| "The filter improves the search" | "It costs nothing for people with access" |
| "The deeper ranking made the answers better" | "It finds more documents. Better answers are not proven" |
| "It does not hallucinate" | "Numbers and names are checked in code. About one in seven new questions still got a wrong answer without a warning" |
| "The demo is 59% right" | "59% with the smallest of its three models. The larger ones were not tested at this size" |

**If an older resume says 302 questions and this page 303:** after the labels were corrected, one more question has an employee without access. The result is the same.
**If it says 77.7% and this page 78.7%:** the older number is from the large ranking model with 50 documents. The newer one is from the small model of 2026, which needs no GPU.

## On your resume

- Built a permission-aware RAG assistant over 512K company documents. Filtering before retrieval cut the share of unauthorized queries that surfaced a forbidden file from 97.4% to 0 (303 queries).
- Raised recall@10 from 69.1% to 78.7% on 282 held-out questions with a BM25 index written from scratch, static embeddings, model-written search terms and a cross-encoder.
- Checked access lists against the source records with a second implementation (85 million user and document pairs) and closed 386 over-shared documents that the leak test could not see.
