# 📘 Ask My Playbook

> **Interview my Scrum Master playbook, live: [ask-my-playbook.streamlit.app](https://ask-my-playbook.streamlit.app)**
> Ask a real delivery question and get an answer grounded in my own written practices, with the exact section cited. If the playbook doesn't cover it, it says so instead of guessing.

**Try asking:**
- *How do you run a retrospective when the team uses AI tools?*
- *What do you do when a stakeholder escalates over your head?*
- *How do you coach a team that treats Scrum events as a checklist?*

**Why it matters for hiring managers:** it shows how I run delivery (practices, templates, frameworks) and that I can ship a working AI-assisted tool, with retrieval you can inspect and answers you can verify against the source.

**Stack:** Python · Streamlit · TF-IDF + SVD retrieval over 63 playbook sections · Nebius Token Factory (`zai-org/GLM-5.4`) for grounded, cited answers.

`retrieval: TF-IDF + SVD (zero-dependency default) → optional MiniLM upgrade` · `generation: Nebius Token Factory (GLM-5.4), grounded + cited`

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
│ 1. Retrieval         │     TF-IDF + truncated SVD over 63 section-level
│    (rag/retriever.py)│     chunks of the playbook (rag/chunking.py splits
└──────────┬───────────┘     every practice/template/framework by its ## headings)
           │ top-5 matching sections
           ▼
┌─────────────────────┐     one Nebius Token Factory call, strictly
│ 2. Generation        │     instructed to answer only from the retrieved
│    (rag/llm.py)      │     text and to cite which sections it used —
└──────────┬───────────┘     and to say "the playbook doesn't cover that"
           │                 rather than improvise, when it doesn't
           ▼
     answer + citations
```

**Retrieval is deliberately free and local — that's a design choice, not a shortcut.** It's the part of a RAG app that runs on every keystroke and every rebuild, so `rag/embeddings.py` defaults to a scikit-learn TF-IDF + SVD model instead of a paid embeddings API: zero dependencies beyond PyPI, zero model download, zero rate limit, fully reproducible the moment someone clones the repo. Set `EMBEDDING_BACKEND=minilm` and rerun `scripts/build_index.py` to upgrade retrieval to real sentence embeddings ([sentence-transformers](https://www.sbert.net/)) — the interface is already pluggable for it, it's a one-line swap.

**Generation is the one step that costs anything**, and it's where the model has to actually reason over text rather than just match keywords — so that's where a hosted model on [Nebius Token Factory](https://tokenfactory.nebius.com) earns its keep. The system prompt (`rag/prompts.py`) is strict: answer only from the retrieved excerpts, cite the section, refuse to fill gaps from general training.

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
cli.py                  terminal chat, no UI dependency
tests/                  unit tests for chunking, retrieval, and the LLM call shape
```

## Run it locally

```bash
git clone https://github.com/saikatsunilganguly-cpu/ask-my-playbook.git
cd ask-my-playbook
pip install -r requirements.txt

# Retrieval works immediately — the index ships prebuilt:
python cli.py

# Generation needs a free Nebius Token Factory key (https://tokenfactory.nebius.com):
cp .env.example .env   # fill in NEBIUS_API_KEY, then:
export $(cat .env | xargs)
python cli.py
# or, for the chat UI:
streamlit run app.py
```

Run the tests with:

```bash
python -m unittest discover -s tests
```

## Re-syncing the playbook content

`data/playbook-src/` is a vendored snapshot of the Scrum-Master-Playbook repo (not a git submodule, to keep this repo self-contained for anyone cloning it). When the playbook changes:

```bash
# from a checkout of Scrum-Master-Playbook:
cp -r practices templates frameworks README.md /path/to/ask-my-playbook/data/playbook-src/
python scripts/build_index.py
```

## Deploying a public demo (Hugging Face Spaces)

1. Create a new **Streamlit** Space on [huggingface.co/new-space](https://huggingface.co/new-space).
2. Push this repo to it (`git remote add space https://huggingface.co/spaces/<you>/ask-my-playbook && git push space main`), or connect it to this GitHub repo directly from the Space's settings.
3. In the Space's **Settings → Variables and secrets**, add `NEBIUS_API_KEY` as a **secret** (never commit it — `.env` is gitignored here for exactly that reason).
4. The Space builds `app.py` with `requirements.txt` automatically. Retrieval works immediately from the committed `/index`; generation comes alive as soon as the secret is set.

## Troubleshooting

**Every question returns the same chunks with ~0.00 scores**, often alongside a `scikit-learn version X, using version Y` warning: the committed `/index` was built with a different scikit-learn version than you have installed, and the pickled vectorizer silently returns near-zero vectors across that mismatch instead of erroring. Fix:

```bash
python scripts/build_index.py
```

This rebuilds the index with whichever scikit-learn you actually have. The retriever also checks this itself now and raises a clear `RuntimeWarning` naming the fix, rather than leaving you to notice from the scores alone.

**`openai.AuthenticationError: 401 Unable authenticate`**: either `NEBIUS_API_KEY` is wrong/unset, or (if you're reusing a key tied to a former employer's org) that org's access to Token Factory may have been revoked after offboarding. Check that you can still sign in at tokenfactory.nebius.com and that the key shows as active there; if not, create a new key under your own personal account.

## What this is *not*

It's not a general Agile chatbot — ask it something the playbook doesn't cover (say, a question about a specific ticketing tool) and it should tell you that plainly rather than invent an answer. That refusal is the point: a RAG demo is only convincing if it's honest about the edges of its own knowledge.

---

Part of my AI-for-Scrum-Masters portfolio. See also: [Scrum-Master-Playbook](https://github.com/saikatsunilganguly-cpu/Scrum-Master-Playbook) (the source content), [AI-for-Scrum-Masters](https://github.com/saikatsunilganguly-cpu/AI-for-Scrum-Masters), [Groan-Up Fact Check](https://github.com/saikatsunilganguly-cpu/groan-up-fact-check).
