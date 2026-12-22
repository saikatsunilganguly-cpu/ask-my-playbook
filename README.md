# 📘 Ask My Playbook

> **Interview my Scrum Master playbook, live: [ask-my-playbook.streamlit.app](https://ask-my-playbook.streamlit.app)**
> Ask a real delivery question and get an answer grounded in my own written practices, with the exact section cited. If the playbook doesn't cover it, it says so instead of guessing.

![Ask My Playbook answering "How do you run a retrospective?" with cited sections and the model that served it](docs/demo.png)

**Try asking:**
- *How do you run a retrospective?*
- *What is your escalation path, and how fast does it move?*
- *How do you build trust with a new team?*
- *How do you deliver bad news to stakeholders?*

**What to expect:** the first visit after a quiet period shows Streamlit's "wake this app" button (free hosting sleeps when idle); click it and wait ~30 seconds. Every answer ends with the sections it drew on and a line naming the model and endpoint that actually produced it.

**Why it matters for hiring managers:** it shows how I run delivery (practices, templates, frameworks) and that I can ship and verify a working AI-assisted tool, with retrieval you can inspect and answers you can check against the source.

**Stack:** Python · Streamlit · character n-gram TF-IDF retrieval over 93 playbook sections · Nebius Token Factory (`zai-org/GLM-5.4`, EU endpoint) for grounded, cited answers.

A retrieval-augmented chatbot over my own [Scrum-Master-Playbook](https://github.com/saikatsunilganguly-cpu/Scrum-Master-Playbook) — ask it a Scrum Master / Agile delivery question and it answers **only from what I've actually written**, citing the exact section, rather than blending in generic Agile advice from the internet.

It's a small, honest demonstration of two things at once: the delivery/people-first practice captured in the playbook, and the RAG engineering used to make that practice queryable.

## Why this exists

A written playbook is static — useful once, then it sits in a repo. This turns it into something a hiring manager, a teammate, or a curious recruiter can actually interrogate: "how do you run a retro with AI tools?", "what do you do when a stakeholder escalates over your head?" — and get an answer grounded in the real document, with the section named, not a hallucinated best-practices essay.

## How it works

```
question
   │
   ▼
┌─────────────────────┐     local, free, no API call
│ 1. Retrieval         │     character n-gram TF-IDF over 93 section-level
│    (rag/retriever.py)│     chunks of the playbook (rag/chunking.py splits
└──────────┬───────────┘     every practice/template/framework by its ## headings)
           │ top-6 matching sections
           ▼
┌─────────────────────┐     one Nebius Token Factory call, strictly
│ 2. Generation        │     instructed to answer only from the retrieved
│    (rag/llm.py)      │     text and to cite which sections it used —
└──────────┬───────────┘     and to say "the playbook doesn't cover that"
           │                 rather than improvise, when it doesn't
           ▼
     answer + citations
```

**Retrieval is deliberately free and local — that's a design choice, not a shortcut.** It's the part of a RAG app that runs on every keystroke and every rebuild, so `rag/embeddings.py` defaults to a scikit-learn character n-gram TF-IDF model instead of a paid embeddings API: no dependencies beyond PyPI, zero model download, zero rate limit, fully reproducible the moment someone clones the repo. Set `EMBEDDING_BACKEND=minilm` and rerun `scripts/build_index.py` to upgrade retrieval to real sentence embeddings ([sentence-transformers](https://www.sbert.net/)) — the interface is already pluggable for it, it's a one-line swap.

**Generation is the one step that costs anything**, and it's where the model has to actually reason over text rather than just match keywords — so that's where a hosted model on [Nebius Token Factory](https://tokenfactory.nebius.com) earns its keep. The system prompt (`rag/prompts.py`) is strict: answer only from the retrieved excerpts, cite the section, refuse to fill gaps from general training.

## The visitor experience

- **Topic paths** (retrospectives, conflict, facilitation, working agreements, 5-3-5, delivery) and follow-up suggestions. Each one is only a question sent through the pipeline above, and a test checks that it retrieves the section it is meant to.
- **Sources you can read in place.** Sections the answer cites expand on the page; the rest of the six are listed separately.
- **First-person voice, written by AI.** Answers use the playbook's own "I"; the page says they are AI-written, and the assistant will say it is not Sai if asked.
- **A gentle reveal, not fake streaming.** The complete answer arrives, then appears paragraph by paragraph over about a second. The Animations toggle or your system's reduced-motion setting turns it off.

## Project layout

```
data/playbook-src/     vendored copy of the Scrum-Master-Playbook markdown
rag/
  chunking.py           splits each file into ## section-level chunks
  embeddings.py         pluggable embedding backend (tfidf default, minilm optional)
  retriever.py          loads the prebuilt index, does the similarity search
  prompts.py            the "answer only from context" system prompt
  llm.py                Nebius Token Factory call (OpenAI-compatible API)
scripts/build_index.py  rebuilds /index from data/playbook-src
index/                  prebuilt index, committed — works out of the box
app.py                  Streamlit chat UI
ui/journey.py           topic paths and follow-up questions (questions only, no answers)
ui/answers.py           citation, refusal and formatting helpers
cli.py                  terminal chat, no UI dependency
tests/                  46 tests: chunking, retrieval, LLM call, suggestions, citations and the app itself (headless, model mocked)
docs/demo.png           screenshot of the live app
```

## Run it locally

```bash
git clone https://github.com/saikatsunilganguly-cpu/ask-my-playbook.git
cd ask-my-playbook
pip install -r requirements.txt

# Retrieval works immediately — the index ships prebuilt:
python cli.py

# Generation needs a Nebius Token Factory API key (https://tokenfactory.nebius.com):
cp .env.example .env   # fill in NEBIUS_API_KEY, then:
export $(cat .env | xargs)
python cli.py
# or, for the chat UI:
streamlit run app.py
```

Run the tests (install the requirements first, otherwise several error on missing packages; they need no network and no API key):

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
```

The same command runs in GitHub Actions on every push.

## Re-syncing the playbook content

`data/playbook-src/` is a vendored snapshot of the Scrum-Master-Playbook repo (not a git submodule, to keep this repo self-contained for anyone cloning it). When the playbook changes:

```bash
# from a checkout of Scrum-Master-Playbook:
cp -r practices templates frameworks README.md /path/to/ask-my-playbook/data/playbook-src/
python scripts/build_index.py
```

## Deploying (how the live demo is hosted)

The demo runs on [Streamlit Community Cloud](https://streamlit.io/cloud), deployed from `main` of this repo with `app.py` as the entry point.

1. Create the app from this GitHub repo.
2. In the app's **Settings → Secrets**, add `NEBIUS_API_KEY = "..."`. Never commit it: `.env` and `.streamlit/secrets.toml` are gitignored, and the key is only ever read from the environment.
3. Optional overrides in the same place: `NEBIUS_MODEL`, `NEBIUS_BASE_URL`. Defaults are `zai-org/GLM-5.4` and `https://api.tokenfactory.eu-south1.nebius.com/v1/`.
4. Every answer shows the model name the API reported and the endpoint host, so you can confirm what is really running. The same line is written to the app log.

## Troubleshooting

**Generation failed (`NotFoundError` / 404)**: the model name or the endpoint is wrong for your account. Token Factory accounts can be region-pinned, so the generic host may 404 where your region's host works. List the models your key can use with `GET <base_url>/models` and set `NEBIUS_MODEL` / `NEBIUS_BASE_URL` to match.

**`AuthenticationError` (401)**: `NEBIUS_API_KEY` is missing, mistyped or revoked. Check the key shows as active on your Token Factory account and create a new one if not.

**scikit-learn version warning**: the committed index records the scikit-learn version that built it. On a mismatch the retriever warns and refits the (tiny) index in memory so results stay correct; run `python scripts/build_index.py` to make it permanent.

## Limitations (honest edges)

- **Not a general Agile chatbot.** It only knows what is in the playbook. For something the playbook doesn't cover it should say so, and that refusal is the point.
- **It sees six sections, not the whole playbook.** "Not covered" is judged from those, so different wording can change the result. "How do you use Fist of Five?" misses the facilitation table that the suggested phrasing finds.
- **No token streaming.** Citation and refusal checks need the whole answer, so the app shows what it found while the model writes.
- **Retrieval is lexical.** Character n-gram TF-IDF matches words, not meaning. It recovers the sections a question needs well on the checks in `tests/test_retrieval_quality.py`, but it can miss: for "How do you handle conflict between two team members?" the *Conflict Resolution > My process* section is not retrieved. `EMBEDDING_BACKEND=minilm` is the planned upgrade.
- **Tiny evaluation.** Retrieval quality was measured on a small hand-written question set, not a benchmark. Treat the numbers as a regression guard, not a claim.
- **Generation is a hosted LLM.** The prompt forbids outside knowledge, but a model can still paraphrase loosely; the cited sections are there so you can check.
- **Free hosting sleeps** when idle, so the first request after a quiet period is slow.

---

Part of my AI-for-Scrum-Masters portfolio. See also: [Scrum-Master-Playbook](https://github.com/saikatsunilganguly-cpu/Scrum-Master-Playbook) (the source content), [AI-for-Scrum-Masters](https://github.com/saikatsunilganguly-cpu/AI-for-Scrum-Masters), [Groan-Up Fact Check](https://github.com/saikatsunilganguly-cpu/groan-up-fact-check).
