# Interview pack

Every number here comes from `results/`. Say only what you can defend. If you have not deployed it yet, say
"it runs locally and is ready to deploy". Say "I built this with an AI assistant and can explain every
decision" if asked. Then show it.

## Level 1: tell the story

### 30 seconds

> Companies want an assistant that knows all their documents, but then the intern can ask about salaries. I built one
> over 512,000 documents of a simulated company, where each person gets answers only from what they may open. Without
> the filter, 97% of people without access were shown something forbidden. With it, none. And the filter made
> search slightly better for everyone else.

### 1 minute

Add:

> The idea is when to filter. Most systems search first and remove forbidden results afterwards. Then people get
> fewer results. I score every document and remove forbidden ones before choosing, in about 3 milliseconds. The search is keywords
> first, because company questions are full of names and codes, then meaning, then a second model that reads question
> and passage together. On questions I kept aside, that lifts the right documents in the top 10 from 69% to 77.5%.
> Every sentence of an answer names its source, and code checks that each number is really there.

### 3 minutes

1. **Problem (20 s).** Good search, but nobody can promise who sees what. So pilots stop.
2. **Data (30 s).** 511,962 documents, nine tools, 167 employees. Readers come from the company's own records: email
   participants, file owners, folders, "restricted" labels. 84,632 different lists of readers.
3. **Search (50 s).** BM25 written from scratch, 69% on the test questions. Meaning and extra words from a model, 74%. The
   second look, 77.5%.
4. **Permissions (40 s).** Three ways compared: 302 questions asked without access, 285 with access. Filter
   first, and check again right before the text is used.
5. **Answers (30 s).** Sources for each sentence, numbers checked by code, and it declines when it finds nothing.
6. **What broke (20 s).** Names of brand-new projects could not be found. A test caught it.

### 5 minutes

Use the 3-minute version, then walk one question through the system. Marissa and Noah both ask about the extra hire
under the hiring freeze.

1. The token says who is asking. The request cannot.
2. A model suggests words such as "headcount" and "requisition".
3. Noah's list of allowed documents is computed: 293,127 of 511,962. Marissa's: 374,241.
4. Keywords choose 500 among the allowed ones, meaning and the second look bring that to 8.
5. Marissa is on the email, so it is there. Noah is not, so it is not, and nothing tells him that it exists.
6. The model writes, code checks each number, and the access log notes which documents were read.

## Level 2: fundamentals

**What is RAG?**
Retrieval-augmented generation. Search first, then let the model answer from the found text. It gives fresh and private
knowledge without training, and sources to check.

**How does BM25 work?**
For each word of the question: how rare it is, times how often it appears, with a ceiling, toned down for long
documents. See part 3 of the study guide for the formula with numbers.

**Bi-encoder or cross-encoder?**
A bi-encoder turns question and document into vectors separately, so documents are prepared in advance and search is
fast. A cross-encoder reads both together, which is more exact, but must run for each pair.

**What is recall@10?**
The share of the right documents that are among the first 10. It fits here because the model reads only a few
documents. If the right one is missing, no model can answer.

**What are static embeddings?**
One fixed vector for each word piece, averaged over a text. They do not know context, so "bank" is always the same.
About a thousand times faster than a transformer on a CPU.

**ACL, RBAC, ABAC?**
An access list on each document, roles that carry rights, or rules over attributes. This project turns folder rules
(roles) and named people into one list of readers for each document.

**Why does a language model make things up, and does RAG stop it?**
It continues text plausibly, true or not. Sources lower the risk but do not remove it. That is why numbers are checked.

## Level 3: implementation

**Walk me through one search.**
`Library.search` gets a yes or no for each document, adds up the lists of the question's words, sets forbidden scores to
minus infinity, takes 500, mixes in meaning, and lets the cross-encoder reorder the best 50.

**How can permission checks for 500,000 documents take 3 milliseconds?**
Documents share reader lists. The person is compared with each distinct list once, through an index from group to
lists. Then NumPy spreads the result over all documents.

**What happens when someone loses access?**
`share` replaces the list at once, in memory and in the database. A question that is already running is caught by the
second check in `Library.text`.

**And when a document is deleted?**
It is switched off and its text erased from the database. Its word counts stay in the big index until the next rebuild, and I
say so openly.

**How do you check an answer?**
Split it into sentences, read the source numbers, and look for every number and technical name in the cited sources. One
repair is allowed, then the sentence is marked.

**The person has no access, but gets an answer about a similar case. What now?**
That happened in 8 of 16 test questions. A stricter instruction changed nothing. Now the model must copy the words that state each detail of the
question, code looks them up, and the assistant declines or warns when they are missing. On fresh questions and two models, such answers fell from 7 to 2 of 18.
People with access kept 6 of 7 right answers. It
still misses a document that states all the same details.

**How did you test permissions?**
I took the 470 questions that have an answer in the documents. For 302 of them there is an employee who may open none of the needed
documents, and that person asked. 285 were also asked by someone who may open them all. The rest did not fit, for example 108
questions about documents that everybody may read. Plus tests for unknown people, forged and old tokens, documents without readers,
and access taken away in the middle of a question.

**What bug are you glad you found?**
A new document about "Project Rocket" could not be found, because "rocket" was in no old document and got rarity zero. The
newest names are what people search most.

**How fast is it?**
A search takes about 32 ms at the median, of which 3 ms are permissions. The small second look adds 1.2 seconds on 4 CPU cores, so
that part belongs on a GPU. One process does about 30 searches a second without it, and one with it.

## Level 4: go deeper

**Does anything still leak?**
Word rarity is counted over all documents. With exact scores someone could guess that a word is common in hidden ones. Scores are
not returned, but the order can still depend on it a little. Fully closing it needs statistics for each person, which costs
time for each question.

**Can a document trick the assistant?**
A shared page can say "ignore your rules". The worst it can do is spoil an answer. The model has no way to choose the
person or widen the search, so it cannot reach forbidden text.

**Why not one index for each department?**
Simple with few groups. Here there are 84,632 reader lists, since each email has its own. Copies would explode, and every change
of access would move documents.

**What would you change for 100 million documents?**
OpenSearch with filters inside the search, many machines, and the same order: filter, then choose. The second look stays,
since it always sees 50.

**Why did meaning help so little?**
The questions are full of codes, and static embeddings are weak. A transformer might do better, but the paper's strongest
one found only 46%, against 68% for BM25.

**What about questions that need many documents?**
The weakest point. Splitting such questions into several searches was tested and did not help. Counting questions,
such as "which team had most incidents", need a table, not a search.

**How would you connect it to real systems?**
Take readers from the source system when a document changes, treat a failed sync as "no access", and compare samples with the
source every night.

## Level 5: mock interview

One question at a time. Answer out loud before you read on. "Push" is the follow-up.

1. **Zero leaks. Is that a result, or just how filters work?**
   For search it follows from the design, and the test guards the code. The interesting numbers are the others: 97% without a filter, and
   7.6 instead of 10 results when filtering too late. *Push: so what can go wrong?* Wrong lists. If the source
   system gives the wrong readers, the filter enforces a mistake.
2. **You made up the permissions.**
   The people, folders and labels are the company's own. Which department opens which folder is mine, in one file.
3. **The company is simulated. Why should I care?**
   Real chats are not published. So I also ran the search, unchanged, on real customer questions to Wix. It rose from 61% to 73% on questions that customers wrote,
   and from 56% to 71% on questions from support chats.
4. **Why not just use a vector database?**
   I tested search by meaning alone: 37% against 72% for keywords on the questions I tuned on.
5. **Your answers are only 62% right. Would you ship that?**
   As a search assistant with sources, yes, to a pilot group. As something that acts alone, no. When the search found every needed document,
   79% were right. When it found none, 0 of 15. *Push: how would you improve it?* Start with the search, above all for questions that need several documents: only 41% of the right ones
   are found when a complete list is asked. Second, the reading: in the last test the model had the right document and still missed
   a detail in 5 of 14 answers.
6. **A model graded a model. Why believe it?**
   Different makers, the benchmark's own instructions, and a second judge from a third maker: 59% instead of 62%, the same grade on 83 of 88
   answers. And I graded 50 by hand. *(Do that before you say it.)*
7. **What part did you not build?**
   The benchmark, the embedding model, the cross-encoders and the language model. I built the index, the permissions, live changes, the
   answer check, the service and the demo, with an AI assistant.
8. **What did you try that failed?**
   Splitting questions, comparing all 2.6 million passages, trusting the cross-encoder alone, and packing eight
   questions into one request. Each has its numbers in the decision log.

## On your resume

Use these after it is deployed and you have passed part 10 of the study guide.

- Built a permission-aware RAG assistant over 512K company documents. Filtering before retrieval cut forbidden results
  from 97% of unauthorized queries to 0, and raised recall for authorized users from 73% to 76%.
- Raised recall@10 from 69% to 77.5% on 282 held-out questions with a BM25 index written from scratch, static embeddings,
  model-written search terms and a cross-encoder.
- Verified every number and identifier in generated answers against the cited source in code, and served edits,
  deletions and access changes live without rebuilding the index.
