# Put it online for free

The demo runs on a Hugging Face Space with the free shared GPU (ZeroGPU). In December 2026, Hugging Face gives it to free accounts with a
confirmed email address that are older than 30 days, for up to two Spaces. A free Space needs no card. **If a page asks for payment or marks
Gradio as "Paid", stop there.**

1. Make a free key at [Groq](https://console.groq.com/keys). Stay on the free plan and add no credit card, then it can never cost
   anything. The app sees from the key which service it belongs to and tries three free models in turn.
2. Run `python deploy/make_space.py`. It collects the files in the folder `space-upload`.
3. On Hugging Face choose **New Space**, name `company-assistant`, license **mit**, SDK **Gradio** with the **Blank** template, hardware
   **ZeroGPU**, visibility **Public**.
4. In the Space open **Settings**, then **Variables and secrets**, and add a **secret** (not a variable, which everybody can read) with
   the name `MODEL_KEY` and your key as the value.
5. Open **Files**, then **Contribute** or **Add file**, then **Upload files**. Drag in everything **inside** `space-upload`, not the folder
   itself. `README.md` replaces the one that is there.
6. Before you commit, check that the list shows paths such as `src/company_assistant/build.py`. If the folders are gone, use the command
   below instead.
7. Commit. The first start downloads the documents (1.4 GB) and builds the index. Allow 10 to 15 minutes after the build. The log counts
   along.
8. Play the first example. Marissa gets the answer. Noah is told that nothing was found in the
   documents he may open.

The same upload from a terminal, inside `space-upload`:

```
pip install -U huggingface_hub
hf auth login
hf upload YOUR-NAME/company-assistant . --repo-type space
```

`hf auth login` asks for a token with write access from [your settings](https://huggingface.co/settings/tokens). Keep it to yourself.

If the build fails, copy the last 20 lines of the log.

Good to know before you share the link:

- One question for two people takes three to five requests. Groq's free plan gives each model 100 requests and about 200,000 tokens a day,
  enough for roughly 30 answers per model, and 8,000 tokens a minute, about one answer. When all are used up, the page waits up to a minute by itself.
- For more, add the secret `SECOND_KEY` with a free [OpenRouter](https://openrouter.ai/settings/keys) key (50 requests a day). It answers
  when all models of the first key are over their limit. Free models there can be down for hours: on December 24, 2026, the one used in
  the experiments was.
- The GPU has free minutes for each visitor. When they are used up, the small model takes over on the CPU.
- After an answer is written, one more small check runs on the CPU, about a second. The variable `FIT_CHECK` set to `off` turns it off.
- A Space without visitors goes to sleep and builds the index again when it wakes up. Open it before an interview.
- If the start takes too long, set the *variable* `DOCUMENTS` to `100000`.
- The Space pins PyTorch 2.13.0, since ZeroGPU supports only some versions.
- Without a GPU at hand, the start and the switch to the small model were tested against an imitation of the GPU service, with 20,000
  documents. The large model on the real GPU is tested only once the Space runs. Watch the log on the first question: "no GPU" means that
  the small model answered.
