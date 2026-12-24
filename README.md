# 📘 Ask My Playbook

> **Interview my Scrum Master playbook, live: [ask-my-playbook.streamlit.app](https://ask-my-playbook.streamlit.app)**
> Ask a real delivery question and get an answer grounded in my own written practices, with the exact section cited. If the playbook doesn't cover it, it says so instead of guessing.

![Ask My Playbook as an open leather field notebook, part-way through writing an answer in ink onto the ruled page](docs/demo.webp)

**Try asking:**
- *How do you run a retrospective?*
- *What is your escalation path, and how fast does it move?*
- *How do you build trust with a new team?*
- *How do you deliver bad news to stakeholders?*

**What to expect:** the first visit after a quiet period shows Streamlit's "wake this app" button (free hosting sleeps when idle); click it and wait ~30 seconds. Every answer ends with the sections it drew on and a line naming the model and endpoint that actually produced it.

**Why it matters for hiring managers:** it shows how I run delivery (practices, templates, frameworks) and that I can ship and verify a working AI-assisted tool, with usage limits, tests and answers you can check against the source.

**Stack:** Python · Streamlit · Nebius Token Factory (`zai-org/GLM-5.4`, EU endpoint) reading all 123 playbook sections · checked citations · local TF-IDF search as the fallback.

A grounded chatbot over my own [Scrum-Master-Playbook](https://github.com/saikatsunilganguly-cpu/Scrum-Master-Playbook) — ask it a Scrum Master / Agile delivery question and it answers **only from what I've actually written**, citing the exact section, rather than blending in generic Agile advice from the internet.

It's a small, honest demonstration of two things at once: the delivery/people-first practice captured in the playbook, and the engineering used to make that practice queryable.

## Why this exists

A written playbook is static — useful once, then it sits in a repo. This turns it into something a hiring manager, a teammate, or a curious recruiter can actually interrogate: "how do you run a retro with AI tools?", "what do you do when a stakeholder escalates over your head?" — and get an answer grounded in the real document, with the section named, not a hallucinated best-practices essay.

## How it works

```
question + all 123 playbook sections
   │
   ▼
One Nebius Token Factory call      told to answer only from the playbook, cite the
(rag/llm.py, rag/prompts.py)       sections it used, and say when it isn't covered
   │
   ▼
Citation check (ui/answers.py)     every citation must match a real section
   │
   ▼
answer + sections you can open     no answer? a local word search shows the closest 8
```

**Why it reads everything.** The app used to search for six matching sections and send only those. That search matches words, not meaning, so "Two teammates keep clashing" missed the conflict guide and the app wrongly said the playbook didn't cover it. The whole playbook is about 17,000 tokens, small enough to send complete, so a search miss can no longer hide a section. The trade-off is that each question costs more. If the playbook grows several times over, search earns its place again.

**The local search is still here** (`rag/retriever.py`, character n-gram TF-IDF). It is free, and it shows the closest sections when there is no cited answer or the model can't be reached.

**Usage limits** (`ui/limits.py`): 600 characters a question, 25 questions a visit and 100 a day, plus a cap on answer length. Change them with `MAX_QUESTIONS_PER_VISIT` and `MAX_QUESTIONS_PER_DAY`. The daily count restarts with the app and a visitor can reload the page, so set a spending limit on the Nebius account too.

## The visitor experience

- **Topic paths** (retrospectives, conflict, facilitation, working agreements, 5-3-5, delivery) and follow-up suggestions. Each one is only a question sent to the model like any other, and a test checks that the section it is meant to reach exists and ranks among the closest.
- **Sources you can read in place.** Sections the answer cites expand on the page.
- **First-person voice, written by AI.** Answers use the playbook's own "I"; the page says they are AI-written, and the assistant will say it is not Sai if asked.
- **Privacy.** The page asks people to leave out names and confidential details, and says the question goes to Nebius. The app doesn't store questions or write them to its log.
- **Safety first.** If someone may be in danger, the answer leads with getting help.
- **Answers written in ink.** The reply streams from the model and is written onto the ruled page as it arrives. "Skip animation" shows everything received so far; the Animations toggle or your system's reduced-motion setting turns the effect off.
- **Pages, not a chat log.** Each question gets its own page. Earlier ones are listed on the card in the cover pocket and reopen without another model call.

## The notebook

The look lives in three files: `ui/notebook.css` (leather, paper, type), `ui/notebook.py` (the layout) and `ui/ink.js` (the writing).

- **Ruled lines are the grid.** Every height and gap on the page is a multiple of one line, so text sits on the rules at every size.
- **How the ink works.** Fonts are outlines with no record of pen strokes, so true stroke-by-stroke handwriting isn't possible with live text. Each word is uncovered by a slanted edge moving left to right, goes down dark, then dries. The words are real text throughout, and nothing already written moves.
- **Streaming through Streamlit.** Streamlit remounts a component whenever its data changes, which would restart the ink. So streamed text goes in a hidden element beside the component, which reads it from there.
- **The source list is held back while an answer streams**, because citations are only shown once they've been checked against real sections.
- **Light to load.** Three generated textures and five font files, about 220 KB in total, served from `/static`. Fonts: [La Belle Aurore](https://fonts.google.com/specimen/La+Belle+Aurore), [Alegreya](https://fonts.google.com/specimen/Alegreya) and [Caveat](https://fonts.google.com/specimen/Caveat) for the name on the cover, all under the SIL Open Font License.

Styling hooks are Streamlit's documented `st-key-*` classes where possible. The question box, topic list and sources also rely on Streamlit's own class names, which is why the version is pinned.

## Project layout

```
data/playbook-src/     vendored copy of the Scrum-Master-Playbook markdown
rag/
  chunking.py           splits each file into ## section-level chunks
  embeddings.py         pluggable embedding backend (tfidf default, minilm optional)
  retriever.py          loads the sections and does the fallback word search
  prompts.py            the "answer only from context" system prompt
  llm.py                Nebius Token Factory call (OpenAI-compatible API)
scripts/build_index.py  rebuilds /index from data/playbook-src
scripts/check_answers.py  asks the real model 25 plainly worded questions (costs money)
index/                  prebuilt index, committed — works out of the box
app.py                  Streamlit UI: Ask, Guides and About pages
ui/notebook.py          the notebook: cover, tabs, page, and the hand-off to the ink writer
ui/notebook.css         leather, paper, type and small-screen layout
ui/ink.js               writes answers onto the page as they stream in
static/                 fonts and textures
ui/journey.py           topic paths and follow-up questions (questions only, no answers)
ui/guides.py            the guides as browsable pages, read from the same markdown
ui/limits.py            question, visit and daily limits
ui/answers.py           citation, refusal and formatting helpers
cli.py                  terminal chat, no UI dependency
tests/                  63 tests: chunking, retrieval, LLM call, suggestions, citations and the app itself (headless, model mocked)
docs/demo.webp           screenshot of the live app
```

## Run it locally

```bash
git clone https://github.com/saikatsunilganguly-cpu/ask-my-playbook.git
cd ask-my-playbook
pip install -r requirements.txt

# The word search works immediately — the index ships prebuilt:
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

The same command runs in GitHub Actions on every push to `main` and every pull request.

Those tests use a fake model. To check real answers after changing the prompt, model or playbook, run `python scripts/check_answers.py` with your API key set. It makes 25 model calls.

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
- **It can still miss something.** The model reads the whole playbook, but "not covered" is its judgement, not a guarantee.
- **Sources arrive last.** The answer streams as the model writes, but citations and refusals can only be checked once it is complete.
- **Tiny evaluation.** Real answers are checked on 25 hand-written questions, which test whether it answers and cites a sensible file, not whether every sentence is right. Treat it as a regression guard, not a claim.
- **Generation is a hosted LLM.** The prompt forbids outside knowledge, but a model can still paraphrase loosely; the cited sections are there so you can check.
- **Free hosting sleeps** when idle, so the first request after a quiet period is slow.

---

Part of my AI-for-Scrum-Masters portfolio. See also: [Scrum-Master-Playbook](https://github.com/saikatsunilganguly-cpu/Scrum-Master-Playbook) (the source content), [AI-for-Scrum-Masters](https://github.com/saikatsunilganguly-cpu/AI-for-Scrum-Masters), [Groan-Up Fact Check](https://github.com/saikatsunilganguly-cpu/groan-up-fact-check).
