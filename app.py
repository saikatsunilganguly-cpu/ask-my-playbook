"""Ask My Playbook — the Streamlit app.

Run locally:
    export NEBIUS_API_KEY=...
    streamlit run app.py

Deploy: Streamlit Community Cloud, with NEBIUS_API_KEY in the app's Secrets
(see README.md). The key is never committed.
"""

from __future__ import annotations

import hashlib
import html
import logging
import time
from pathlib import Path

import streamlit as st

from rag.llm import DEFAULT_MODEL, NebiusNotConfigured, answer_with_meta
from rag.retriever import DEFAULT_TOP_K as TOP_K, Retriever
from ui import notebook as nb
from ui.answers import is_not_covered, section_markdown, split_citations, visible_so_far
from ui.guides import grouped, guide_markdown, load_guides, slug_for
from ui.journey import EDGE_QUESTION, PATHS, PATHS_BY_KEY, follow_ups
from ui.limits import MAX_PER_VISIT, MAX_QUESTION_CHARS, DailyLimit

st.set_page_config(
    page_title="Ask My Playbook",
    page_icon="📔",
    layout="wide",
    initial_sidebar_state="collapsed",
)

REPO_URL = "https://github.com/saikatsunilganguly-cpu/Scrum-Master-Playbook"
APP_REPO_URL = "https://github.com/saikatsunilganguly-cpu/ask-my-playbook"
LINKEDIN_URL = "https://www.linkedin.com/in/saikatsunilganguly/"
ROOT = Path(__file__).resolve().parent

SAFETY_PAGE = "when-its-bigger-than-scrum"
FEED_EVERY = 0.07  # seconds between updates to the page while an answer streams in

def content_version() -> str:
    """Changes when the search code or the playbook does. Streamlit keeps cached
    objects across a deploy, so without this new code can meet an old object."""
    files = [ROOT / "rag" / "retriever.py", ROOT / "ui" / "guides.py", ROOT / "index" / "metadata.jsonl"]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


@st.cache_resource(max_entries=1)
def get_retriever(version: str) -> Retriever:
    return Retriever()


@st.cache_resource(max_entries=1)
def get_guides(version: str) -> dict:
    return load_guides(ROOT / "data" / "playbook-src")


@st.cache_resource
def get_daily_limit() -> DailyLimit:
    return DailyLimit()


def source_link(source_path: str) -> str:
    return f"{REPO_URL}/blob/main/{source_path}"


def esc(x: object) -> str:
    return html.escape(str(x), quote=True)


def source_cards(chunks) -> None:
    """The closest sections as links, with their text-match score."""
    rows = "".join(
        f'<li><a href="{esc(source_link(c.source_path))}" target="_blank" rel="noopener">'
        f"{esc(c.doc_title)} › {esc(c.section_heading)}</a> "
        f'<span class="nb-small">text match {c.score:.2f}</span></li>'
        for c in chunks
    )
    st.markdown(f'<ul class="nb-close">{rows}</ul>', unsafe_allow_html=True)


def render_sources(turn: dict) -> None:
    """Cited sections can be read in place; the rest stay tucked away."""
    chunks, status = turn["sources"], turn["status"]
    cited = turn["cited"] if status == "ok" else []
    if cited:
        nb.heading("Where this came from", space_above=True)
        for c in cited:
            with st.expander(f"{c.doc_title} › {c.section_heading}"):
                st.markdown(section_markdown(c, REPO_URL))
                slug = slug_for(c.source_path, GUIDES)
                if slug:
                    st.page_link(guides_page, label="Read the full guide", query_params={"guide": slug})
        return
    if not chunks:
        return
    label = f"{len(chunks)} closest sections by wording"
    if status == "not_covered":
        label += " (not treated as an answer)"
    with st.expander(label, expanded=status in ("error", "limited")):
        source_cards(chunks)


def render_notes(turn: dict) -> None:
    """What belongs under an answer: what to trust, who wrote it, where it came from."""
    if turn["status"] == "not_covered":
        nb.heading("Not in the playbook")
        nb.small(
            f"The AI was given the whole playbook to check, all {len(PLAYBOOK)} sections. "
            "It can still miss something, so the closest ones are below."
        )
    if turn.get("interrupted"):
        nb.small("That answer was interrupted, so what's above is unfinished and its sources weren't checked.")
    if turn.get("unmatched"):
        nb.small("A citation above doesn't match a section of the playbook, so don't rely on it.")
    if turn.get("truncated"):
        nb.small("This answer was cut short. Try asking something narrower.")
    if turn.get("provenance"):
        st.markdown(turn["provenance"], unsafe_allow_html=True)
    render_sources(turn)


def provenance_html(model: str, host: str) -> str:
    return f'<p class="nb-small">Answered by <code>{esc(model)}</code> via <code>{esc(host)}</code></p>'


def answer_turn(question: str, chunks, on_text=None) -> dict:
    """The single generation call for one question. The model gets the whole
    playbook; `chunks` are only the closest matches to show if there's no answer.
    `on_text` is given the answer so far as it streams in."""
    turn = {"role": "assistant", "sources": chunks, "cited": [], "provenance": "", "status": "error"}
    question = question[:MAX_QUESTION_CHARS]
    asked = st.session_state.get("asked_count", 0)
    if asked >= MAX_PER_VISIT or not get_daily_limit().take():
        turn["status"] = "limited"
        turn["content"] = (
            "I've reached the limit on AI answers for now, which keeps this free tool affordable. "
            f"The closest sections are below, and [the whole playbook]({REPO_URL}) is open to read."
        )
        return turn
    st.session_state.asked_count = asked + 1
    so_far = ""

    def arrived(text: str) -> None:
        nonlocal so_far
        so_far = visible_so_far(text)
        if on_text:
            on_text(so_far)

    try:
        result = answer_with_meta(question, PLAYBOOK, on_text=arrived)
        body, cited, unmatched = split_citations(result.text or "", PLAYBOOK)
        if not body:
            turn["content"] = "The model returned an empty reply. The closest sections are below."
            return turn
        turn.update(
            content=body,
            cited=cited,
            unmatched=unmatched,
            truncated=result.truncated,
            status="not_covered" if is_not_covered(body) else "ok",
            provenance=provenance_html(result.model, result.host),
        )
    except NebiusNotConfigured:
        logging.getLogger("ask_my_playbook").error("NEBIUS_API_KEY is not set")
        turn["content"] = "AI answers aren't available right now. The closest playbook sections are below."
    except Exception as e:  # API/network failure: show a clean message, never a traceback
        logging.getLogger("ask_my_playbook").exception("generation failed")
        if so_far:
            turn.update(content=so_far, interrupted=True)
        else:
            turn["content"] = (
                f"I couldn't get an answer written just now (`{type(e).__name__}`). "
                "The closest playbook sections are below."
            )
    return turn


def queue_question(q: str) -> None:
    st.session_state["pending_q"] = q


def retry_last() -> None:
    history = st.session_state.history
    if history and history[-1]["role"] == "assistant":
        history.pop()
    if history and history[-1]["role"] == "user":
        queue_question(history.pop()["content"])


def start_over() -> None:
    st.session_state.history = []
    st.session_state.pop("pending_q", None)
    st.session_state.pop("open_page", None)


def open_page(number: int) -> None:
    st.session_state.open_page = number


VERSION = content_version()
retriever = get_retriever(VERSION)
PLAYBOOK = retriever.all_sections()
GUIDES = get_guides(VERSION)

if "history" not in st.session_state:
    st.session_state.history = []


def question_box() -> None:
    """The next line to write on. What's typed is picked up at the top of the next run."""
    st.container(key="ask_line", gap=None).chat_input(
        "Ask a Scrum Master or Agile delivery question…", key="ask", max_chars=MAX_QUESTION_CHARS
    )


def welcome_page() -> None:
    nb.title("Ask My Playbook")
    st.markdown(
        f"""<p>Bring a real team situation. An AI reads
<a href="{REPO_URL}" target="_blank" rel="noopener">what I've actually written</a> and answers from
that alone, showing you where each answer came from. If it isn't covered, it says so.</p>""",
        unsafe_allow_html=True,
    )
    question_box()
    st.markdown(
        '<p class="nb-small nb-gap">Please leave out names and confidential details. Your question is sent to '
        "an AI service, Nebius, to be answered. This app doesn't save it.</p>",
        unsafe_allow_html=True,
    )
    with nb.card("Where to start"):
        chosen = st.pills(
            "Topic",
            [p.key for p in PATHS],
            format_func=lambda k: PATHS_BY_KEY[k].label,
            default=PATHS[0].key,
            key="path",
            label_visibility="collapsed",
        )
    path = PATHS_BY_KEY[chosen or PATHS[0].key]
    nb.heading(path.intro)
    with st.container(key="prompts", gap=None):
        for i, prompt in enumerate(path.prompts):
            st.button(prompt.question, key=f"ex_{path.key}_{i}", on_click=queue_question, args=(prompt.question,))
    nb.heading("Or test the edges")
    st.markdown(
        '<p class="nb-small">The playbook has nothing on this one. Watch what happens.</p>', unsafe_allow_html=True
    )
    with st.container(key="edges", gap=None):
        st.button(EDGE_QUESTION, key="edge", on_click=queue_question, args=(EDGE_QUESTION,))
    nb.folio(1)


def write_answer(question: str, run: str) -> dict:
    """Ask the model and write the reply onto the page as it arrives."""
    nb.write(
        run, question, live=True, motion=st.session_state.get("motion", True),
        waiting=f"Reading the playbook's {len(PLAYBOOK)} sections and writing an answer. "
        "This usually takes 10 to 20 seconds…",
    )
    feed = nb.Feed(run)
    last = 0.0

    def on_text(text: str) -> None:
        nonlocal last
        if time.monotonic() - last >= FEED_EVERY:
            last = time.monotonic()
            feed.send(text)

    turn = answer_turn(question, retriever.search(question, top_k=TOP_K), on_text)
    turn["run"] = run
    feed.send(turn["content"], done=True)
    return turn


def answer_page(question: str | None) -> None:
    history = st.session_state.history
    if question:
        history.append({"role": "user", "content": question})
        st.session_state.pop("open_page", None)
    asked_at = [i for i, t in enumerate(history) if t["role"] == "user"]
    number = min(st.session_state.get("open_page", len(asked_at)), len(asked_at))
    at = asked_at[number - 1]
    latest = number == len(asked_at)

    clear = st.empty()
    if question:
        # Until this run gets that far, Streamlit leaves the last page's lower half in place.
        clear.markdown(
            '<style>[class*="st-key-rest_"], .st-key-card {display:none !important;}</style>', unsafe_allow_html=True
        )
        st.session_state.runs = st.session_state.get("runs", 0) + 1
        history.append(write_answer(question, str(st.session_state.runs)))
        clear.empty()
        turn = history[-1]
    else:
        turn = history[at + 1] if len(history) > at + 1 and history[at + 1]["role"] == "assistant" else None
        nb.write(
            turn["run"] if turn else f"none_{at}", history[at]["content"], turn["content"] if turn else "",
            live=False, motion=st.session_state.get("motion", True),
        )

    with st.container(key=f"rest_{turn['run'] if turn else 'none'}", gap=None):
        if turn:
            render_notes(turn)
        if latest:
            next_steps(turn)
            question_box()
        nb.folio(number + 1)

    with nb.card("Pages so far"), st.container(key="pages", gap=None):
        for n, i in enumerate(asked_at, 1):
            st.button(
                history[i]["content"], key=f"page_{n}{'_open' if n == number else ''}",
                on_click=open_page, args=(n,),
            )


def next_steps(turn: dict | None) -> None:
    history = st.session_state.history
    if turn is None:
        # A click while an answer was being written stops that run. Ask before spending another call.
        nb.small("That answer was interrupted.")
        st.button("Ask it again", on_click=retry_last, key="resume")
    else:
        if turn["status"] == "error":
            st.button("Try again", on_click=retry_last, key="retry")
        asked = {t["content"] for t in history if t["role"] == "user"}
        used = turn["cited"] or turn["sources"]
        suggestions = follow_ups([c.source_path for c in used], asked, covered=turn["status"] != "not_covered")
        # Don't offer "Keep exploring" after a safety answer, or when no answers are left.
        safety_only = turn["cited"] and all(SAFETY_PAGE in c.source_path for c in turn["cited"])
        if suggestions and turn["status"] != "limited" and not safety_only:
            nb.heading("Keep exploring", space_above=True)
            with st.container(key="next", gap=None):
                for i, q in enumerate(suggestions):
                    st.button(q, key=f"next_{len(history)}_{i}", on_click=queue_question, args=(q,))
    st.button("Start over", on_click=start_over, key="reset")


def ask_page() -> None:
    question = st.session_state.get("ask") or st.session_state.pop("pending_q", None)
    if question or st.session_state.history:
        answer_page(question)
    else:
        with st.container(key="rest_home", gap=None):
            welcome_page()


def guides_page_body() -> None:
    names = [g.slug for _, items in grouped(GUIDES) for g in items]
    guide = GUIDES.get(st.query_params.get("guide", ""))
    if guide:
        st.page_link(guides_page, label="← All guides")
        nb.title(guide.title)
        with st.container(key="guide", gap=None):
            st.markdown(guide_markdown(guide, GUIDES, REPO_URL))
        st.markdown(f"[See this guide on GitHub]({source_link(guide.source_path)})")
        nb.folio(names.index(guide.slug) + 2)
        return
    nb.title("Guides and templates")
    if "guide" in st.query_params:
        nb.small("I couldn't find that guide. Here's everything in the playbook.")
    # notebook.css numbers these links in order, starting at 2, to match the guides' page numbers.
    with st.container(key="contents", gap=None):
        for n, (label, items) in enumerate(grouped(GUIDES)):
            with st.container(key=f"contents_{n}", gap=None):
                nb.heading(label)
                for g in items:
                    st.page_link(guides_page, label=g.title, query_params={"guide": g.slug})
    nb.folio(1)


def about_page_body() -> None:
    nb.title("About")
    st.markdown(
        f"""I'm Saikat Ganguly, or Sai. I work in Agile delivery, and my background covers banking,
retirement and wealth, and eCommerce. I hold PMP, PMI-ACP, CSP-SM and SAFe RTE certifications.

This playbook is how I work: people first, then process, then outcomes for stakeholders.
Start with 5-3-5, my own limit on how much I talk in a one-to-one.

[Connect with me on LinkedIn]({LINKEDIN_URL})"""
    )
    st.page_link(guides_page, label="Read about 5-3-5", query_params={"guide": "5-3-5-relationship-framework"})
    nb.heading("How this app works", space_above=True)
    st.markdown(
        f"1. **The whole playbook.** Your question goes to a model on **Nebius Token Factory** "
        f"(`{DEFAULT_MODEL}`) with all **{len(PLAYBOOK)}** sections, told to answer *only* from them and to cite them.\n"
        f"2. **Checked citations.** Each citation is matched against the real sections, so you can open the ones "
        f"it used. If there's no answer, a local word search shows the closest {TOP_K}.\n"
        f"3. **Honest edges.** If the playbook doesn't cover your question, it says so instead of improvising from "
        f"general Agile knowledge."
    )
    st.markdown(f"[The playbook on GitHub]({REPO_URL})  \n[This app's code]({APP_REPO_URL})")


ask_nav = st.Page(ask_page, title="Ask", default=True)
guides_page = st.Page(guides_page_body, title="Guides", url_path="guides")
about_page = st.Page(about_page_body, title="About", url_path="about")
page = st.navigation([ask_nav, guides_page, about_page], position="hidden")  # the page tabs do this job
nb.styles()
if not st.session_state.get("motion", True):
    nb.no_motion()
with nb.notebook([(ask_nav, "Ask", page is ask_nav), (guides_page, "Guides", page is guides_page),
                  (about_page, "About", page is about_page)]):
    page.run()

with st.container(key="foot", gap=None):
    note = (
        "Written by AI from the playbook only, and it can still paraphrase loosely. Check the cited sources. · "
        if page is ask_nav else ""
    )
    st.markdown(
        f'<p>{note}<a href="{APP_REPO_URL}" target="_blank" rel="noopener">View the code</a></p>',
        unsafe_allow_html=True,
    )
    st.toggle("Animations", value=True, key="motion")
