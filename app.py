"""Ask My Playbook — Streamlit chat UI.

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
from pathlib import Path

import streamlit as st

from rag.llm import DEFAULT_MODEL, NebiusNotConfigured, answer_with_meta
from rag.retriever import DEFAULT_TOP_K as TOP_K, Retriever
from ui.answers import is_not_covered, section_markdown, split_citations, to_blocks
from ui.guides import grouped, guide_markdown, load_guides, slug_for
from ui.journey import EDGE_QUESTION, PATHS, PATHS_BY_KEY, follow_ups
from ui.limits import MAX_PER_VISIT, MAX_QUESTION_CHARS, DailyLimit

st.set_page_config(
    page_title="Ask My Playbook",
    page_icon="📘",
    layout="centered",
    initial_sidebar_state="collapsed",
)

REPO_URL = "https://github.com/saikatsunilganguly-cpu/Scrum-Master-Playbook"
APP_REPO_URL = "https://github.com/saikatsunilganguly-cpu/ask-my-playbook"
LINKEDIN_URL = "https://www.linkedin.com/in/saikatsunilganguly/"
ROOT = Path(__file__).resolve().parent

SAFETY_PAGE = "when-its-bigger-than-scrum"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');
html, body, [class*="css"], .stApp {font-family:'Inter',system-ui,sans-serif;}
.stApp {
  background:
    radial-gradient(900px 500px at 12% -5%, rgba(124,58,237,.35), transparent 60%),
    radial-gradient(800px 500px at 95% 5%, rgba(6,182,212,.28), transparent 60%),
    radial-gradient(700px 600px at 50% 110%, rgba(236,72,153,.18), transparent 60%),
    #070B1A;
}
.block-container {max-width: 800px; padding-top: 4.5rem; padding-bottom: 6rem;}
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer {visibility: hidden;}
@keyframes amp-rise {from {opacity:0; transform:translateY(14px);} to {opacity:1; transform:none;}}
.amp-hero {position:relative; border-radius:28px; padding:2.4rem 2.2rem 2rem; margin-bottom:1.3rem; overflow:hidden;
  background:linear-gradient(160deg, rgba(255,255,255,.08), rgba(255,255,255,.02));
  border:1px solid rgba(255,255,255,.14); backdrop-filter:blur(14px);
  box-shadow:0 30px 80px -30px rgba(124,58,237,.6), inset 0 1px 0 rgba(255,255,255,.18); animation:amp-rise .5s ease both;}
.amp-eyebrow {display:inline-block; font-size:.75rem; font-weight:600; letter-spacing:.14em; text-transform:uppercase;
  color:#C4B5FD; background:rgba(139,92,246,.18); border:1px solid rgba(167,139,250,.35); padding:.3rem .75rem; border-radius:999px;}
.amp-title {font-size:3.1rem; line-height:1.05; font-weight:800; margin:.9rem 0 .8rem; letter-spacing:-.035em;
  background:linear-gradient(90deg,#fff,#C4B5FD 55%,#67E8F9);
  -webkit-background-clip:text; background-clip:text; color:transparent;}
.amp-sub {font-size:1.08rem; color:#CBD5E1; line-height:1.6; max-width:36rem;}
.amp-sub b {color:#fff;}
.amp-sub a {color:#67E8F9; text-decoration:none; border-bottom:1px solid rgba(103,232,249,.4);}
.amp-badges {display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.4rem;}
.amp-badge {font-size:.82rem; font-weight:500; padding:.38rem .85rem; border-radius:999px;
  background:rgba(255,255,255,.07); color:#E2E8F0; border:1px solid rgba(255,255,255,.16);}
.amp-section {font-size:.78rem; font-weight:600; letter-spacing:.14em; text-transform:uppercase; color:#94A3B8;
  margin:1.4rem 0 .5rem;}
.amp-note {font-size:.92rem; color:#CBD5E1; line-height:1.55; margin:.2rem 0 .6rem;}
.amp-flag {display:inline-block; font-size:.78rem; font-weight:600; color:#FCD34D; background:rgba(251,191,36,.1);
  border:1px solid rgba(251,191,36,.35); border-radius:999px; padding:.2rem .7rem; margin-bottom:.4rem;}
div[data-testid="stButton"] > button {width:100%; text-align:left; justify-content:flex-start; border-radius:16px; padding:.85rem 1.05rem;
  color:#E2E8F0; font-weight:500; background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.12);
  backdrop-filter:blur(8px);
  transition:transform .18s ease, border-color .18s ease, box-shadow .18s ease, background .18s ease;}
div[data-testid="stButton"] > button:hover {transform:translateY(-1px); color:#fff; border-color:rgba(167,139,250,.8);
  background:linear-gradient(135deg, rgba(124,58,237,.35), rgba(6,182,212,.25));
  box-shadow:0 10px 24px -14px rgba(124,58,237,.8);}
div[data-testid="stButton"] > button:active {transform:scale(.99);}
div[data-testid="stButton"] > button p {white-space:normal; overflow:visible; text-overflow:clip; text-align:left;}
div[data-testid="stChatMessage"] {border-radius:22px; padding:1.1rem 1.25rem; margin-bottom:.9rem; color:#E2E8F0;
  border:1px solid rgba(255,255,255,.1); line-height:1.65;}
div[data-testid="stChatMessage"] p, div[data-testid="stChatMessage"] li {color:#E2E8F0;}
div[data-testid="stChatMessage"] strong {color:#fff;}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
  background:linear-gradient(135deg, rgba(124,58,237,.35), rgba(99,102,241,.2)); border-color:rgba(167,139,250,.35);}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
  background:linear-gradient(160deg, rgba(255,255,255,.075), rgba(255,255,255,.03)); backdrop-filter:blur(12px);
  box-shadow:0 24px 60px -30px rgba(6,182,212,.45), inset 0 1px 0 rgba(255,255,255,.12);}
.amp-prov {display:inline-flex; align-items:center; gap:.5rem; font-size:.78rem; color:#CBD5E1;
  background:rgba(52,211,153,.08); border:1px solid rgba(52,211,153,.3); padding:.28rem .75rem; border-radius:999px; margin:.4rem 0;}
.amp-dot {width:.5rem; height:.5rem; border-radius:50%; background:#34D399; display:inline-block;}
.amp-prov code {background:transparent; padding:0; color:#fff; font-size:.78rem;}
.amp-src {display:block; text-decoration:none !important; padding:.7rem .9rem; margin:.5rem 0; border-radius:14px;
  background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1); transition:all .18s ease;}
.amp-src:hover {border-color:rgba(34,211,238,.7); background:rgba(34,211,238,.08); transform:translateX(4px);
  box-shadow:0 10px 30px -14px rgba(34,211,238,.6);}
.amp-src-t {display:block; font-weight:600; font-size:.92rem; color:#fff;}
.amp-src-d {display:block; font-size:.78rem; color:#94A3B8;}
.amp-bar {display:block; height:5px; border-radius:5px; background:rgba(255,255,255,.1); margin-top:.5rem; overflow:hidden;}
.amp-bar > span {display:block; height:100%; border-radius:5px; background:linear-gradient(90deg,#8B5CF6,#22D3EE,#F472B6);}
div[data-testid="stExpander"] {border-radius:16px; border:1px solid rgba(255,255,255,.12); background:rgba(255,255,255,.03);}
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary p {color:#E2E8F0;}
div[data-testid="stChatInput"] {border-radius:20px; background:rgba(255,255,255,.06); border:1px solid rgba(167,139,250,.4);
  box-shadow:0 0 30px -8px rgba(124,58,237,.6);}
div[data-testid="stChatInput"] textarea {color:#F8FAFC;}
.amp-foot {text-align:center; font-size:.78rem; color:#94A3B8; margin-top:2.2rem;}
.amp-foot a {color:#67E8F9; text-decoration:none;}
section[data-testid="stSidebar"] {background:rgba(10,14,30,.92); border-right:1px solid rgba(255,255,255,.08);}
section[data-testid="stSidebar"] * {color:#CBD5E1;}
section[data-testid="stSidebar"] h3 {color:#fff;}
/* Real headings, so screen readers can navigate; Streamlit's own sizes are overridden. */
h1.amp-title {font-size:3.1rem !important; font-weight:800 !important; padding:0 !important; margin:.9rem 0 .8rem !important;}
h2.amp-section {font-size:.8rem !important; font-weight:600 !important; line-height:1.4 !important; padding:0 !important; margin:1.5rem 0 .6rem !important;}
h1.amp-title a, h2.amp-section a {display:none;}
div[data-testid="stPageLink"] a {background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.16); border-radius:12px; padding:.45rem .85rem;}
div[data-testid="stPageLink"] a:hover {border-color:rgba(167,139,250,.8);}
.amp-step {background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1); border-radius:14px;
  padding:.8rem .95rem; margin-bottom:.65rem; font-size:.88rem; line-height:1.5;}
.amp-step b {color:#C4B5FD;} .amp-step code {color:#67E8F9; background:transparent;}
@media (max-width:640px) {.amp-prov {display:flex; flex-wrap:wrap; border-radius:14px; max-width:100%; gap:.15rem .45rem;} .amp-prov code {white-space:normal; overflow-wrap:anywhere;} h1.amp-title {font-size:2.2rem !important;} .amp-hero {padding:1.7rem 1.3rem;}}
[class*="st-key-amp_turn_"] {scroll-margin-top:4.5rem;}
/* Only the answer that has just arrived is revealed, a block at a time. */
[class*="st-key-amp_in_"] {animation:amp-rise .4s ease both; animation-delay:1.5s;}
.st-key-amp_in_0 {animation-delay:0s;} .st-key-amp_in_1 {animation-delay:.25s;} .st-key-amp_in_2 {animation-delay:.5s;}
.st-key-amp_in_3 {animation-delay:.75s;} .st-key-amp_in_4 {animation-delay:1s;} .st-key-amp_in_5 {animation-delay:1.25s;}
@media (prefers-reduced-motion: reduce) {* {animation:none !important; transition:none !important;}}
</style>
"""

NO_MOTION_CSS = "<style>* {animation:none !important; transition:none !important;}</style>"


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
    """Retrieved sections as linked cards with their text-match score."""
    top = max((c.score for c in chunks), default=0) or 1.0
    cards = []
    for c in chunks:
        width = max(4, int(100 * max(c.score, 0) / top))
        cards.append(
            f'<a class="amp-src" href="{esc(source_link(c.source_path))}" target="_blank" rel="noopener">'
            f'<span class="amp-src-t">{esc(c.doc_title)} › {esc(c.section_heading)}</span>'
            f'<span class="amp-src-d">{esc(c.source_path)} · text match {c.score:.2f}</span>'
            f'<span class="amp-bar"><span style="width:{width}%"></span></span></a>'
        )
    st.markdown(f'<div class="amp-srcs">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_sources(turn: dict) -> None:
    """Cited sections can be read in place; the rest stay tucked away."""
    chunks, status = turn["sources"], turn["status"]
    cited = turn["cited"] if status == "ok" else []
    if cited:
        st.markdown('<h2 class="amp-section">Where this came from</h2>', unsafe_allow_html=True)
        for c in cited:
            with st.expander(f"📄 {c.doc_title} › {c.section_heading}"):
                st.markdown(section_markdown(c, REPO_URL))
                slug = slug_for(c.source_path, GUIDES)
                if slug:
                    st.page_link(guides_page, label="Read the full guide", query_params={"guide": slug})
        return
    others = chunks
    if not others:
        return
    title = f"📚 {len(others)} closest sections by wording"
    if status == "not_covered":
        title += " (not treated as an answer)"
    with st.expander(title, expanded=status in ("error", "limited")):
        source_cards(others)


def provenance_html(model: str, host: str) -> str:
    return (
        f'<div class="amp-prov"><span class="amp-dot"></span>'
        f"Answered by <code>{esc(model)}</code> via <code>{esc(host)}</code></div>"
    )


def render_answer(turn: dict, fresh: bool = False) -> None:
    """One assistant turn. A fresh answer is laid out in keyed containers so CSS
    can stagger them; the whole text is already there, nothing is faked."""
    step = 0

    def slot():
        nonlocal step
        box = st.container(key=f"amp_in_{step}") if fresh else st.container()
        step += 1
        return box

    if turn["status"] == "not_covered":
        with slot():
            st.markdown('<span class="amp-flag">Not in the playbook</span>', unsafe_allow_html=True)
    for block in to_blocks(turn["content"]):
        with slot():
            st.markdown(block)
    with slot():
        if turn["status"] == "not_covered":
            st.caption(
                f"The AI was given the whole playbook to check, all {len(PLAYBOOK)} sections. "
                "It can still miss something, so the closest ones are below."
            )
        if turn.get("unmatched"):
            st.caption("⚠️ A citation above doesn't match a section of the playbook, so don't rely on it.")
        if turn.get("truncated"):
            st.caption("⚠️ This answer was cut short. Try asking something narrower.")
        if turn.get("provenance"):
            st.markdown(turn["provenance"], unsafe_allow_html=True)
        render_sources(turn)


def answer_turn(question: str, chunks) -> dict:
    """The single generation call for one question. The model gets the whole
    playbook; `chunks` are only the closest matches to show if there's no answer."""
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
    try:
        result = answer_with_meta(question, PLAYBOOK)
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
        turn["content"] = (
            f"I couldn't get an answer written just now (`{type(e).__name__}`). "
            "The closest playbook sections are below."
        )
    return turn


WAITING_CSS = """<style>
[data-testid="stElementContainer"][data-stale="true"], [data-testid="stLayoutWrapper"]:has(> [data-stale="true"]) {display:none !important;}
</style>"""


def show_question_first(turn_no: int) -> None:
    """Streamlit scrolls to the end of a new answer, which on a phone hides its
    start. Bring the question back to the top, unless the reader is scrolling."""
    st.html(
        f"""<script>
(() => {{
  let mine = true;
  const stop = () => {{ mine = false; }};
  ["wheel", "touchstart", "keydown", "pointerdown"].forEach(
    (e) => window.addEventListener(e, stop, {{once: true, passive: true}}));
  const go = () => {{
    const el = document.querySelector(".st-key-amp_turn_{turn_no}");
    if (mine && el) el.scrollIntoView({{block: "start"}});
  }};
  [0, 150, 400, 800, 1300, 2000, 3000, 4500].forEach((ms) => setTimeout(go, ms));
}})();
</script>""",
        unsafe_allow_javascript=True,
    )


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


st.markdown(CSS, unsafe_allow_html=True)
VERSION = content_version()
retriever = get_retriever(VERSION)
PLAYBOOK = retriever.all_sections()
GUIDES = get_guides(VERSION)

if "history" not in st.session_state:
    st.session_state.history = []


def ask_page() -> None:
    pending = st.session_state.pop("pending_q", None)
    # A docked chat box makes Streamlit open the page scrolled to the bottom, which
    # hides the welcome. So it sits inline until there is a conversation.
    welcome = not (st.session_state.history or pending or st.session_state.get("ask"))


    def chat_box(where):
        return where.chat_input("Ask a Scrum Master or Agile delivery question…", key="ask", max_chars=MAX_QUESTION_CHARS)


    typed = None if welcome else chat_box(st)
    question = typed or pending

    if welcome:
        st.markdown(
            f"""
<div class="amp-hero">
  <div class="amp-eyebrow">Scrum Master · Agile Delivery</div>
  <h1 class="amp-title">Ask My Playbook</h1>
  <div class="amp-sub">Bring a real team situation. An AI reads
  <a href="{REPO_URL}" target="_blank" rel="noopener">what I've actually written</a> and answers from
  that alone, showing you where each answer came from. If it isn't covered, it says so.</div>
  <div class="amp-badges">
    <span class="amp-badge">📚 {len(PLAYBOOK)} sections</span>
    <span class="amp-badge">🔎 Cited answers</span>
    <span class="amp-badge">🙅 No guessing</span>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        chat_box(st.container())  # its value is picked up through welcome on the next run
        st.markdown(
            '<div class="amp-note">Please leave out names and confidential details. Your question is sent to '
            "an AI service, Nebius, to be answered. This app doesn't save it.</div>",
            unsafe_allow_html=True,
        )
        left, right = st.columns(2)
        left.page_link(guides_page, label="Browse the guides and templates")
        right.page_link(about_page, label="About me and this app")
        st.markdown('<h2 class="amp-section">Or pick somewhere to start</h2>', unsafe_allow_html=True)
        chosen = st.pills(
            "Topic",
            [p.key for p in PATHS],
            format_func=lambda k: PATHS_BY_KEY[k].label,
            default=PATHS[0].key,
            key="path",
            label_visibility="collapsed",
        )
        path = PATHS_BY_KEY[chosen or PATHS[0].key]
        st.markdown(f'<div class="amp-note">{esc(path.intro)}</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for i, prompt in enumerate(path.prompts):
            cols[i % 2].button(
                prompt.question, key=f"ex_{path.key}_{i}", on_click=queue_question, args=(prompt.question,)
            )
        st.markdown('<h2 class="amp-section">Or test the edges</h2>', unsafe_allow_html=True)
        st.markdown(
            '<div class="amp-note">The playbook has nothing on this one. Watch what happens.</div>',
            unsafe_allow_html=True,
        )
        st.button(EDGE_QUESTION, key="edge", on_click=queue_question, args=(EDGE_QUESTION,))



    def show_question(turn_no: int, text: str) -> None:
        with st.container(key=f"amp_turn_{turn_no}"), st.chat_message("user", avatar="🙂"):
            st.markdown(text)


    for turn_no, turn in enumerate(st.session_state.history, 1):
        if turn["role"] == "user":
            show_question(turn_no, turn["content"])
        else:
            with st.chat_message("assistant", avatar="📘"):
                render_answer(turn)

    if question:
        st.session_state.history.append({"role": "user", "content": question})
        turn_no = len(st.session_state.history)
        show_question(turn_no, question)
        show_question_first(turn_no)

        with st.chat_message("assistant", avatar="📘"):
            progress = st.empty()
            with progress.container():
                # Streamlit leaves the welcome screen on the page, faded, until the answer
                # arrives, which can hide this message. Take it away while we wait.
                st.markdown(WAITING_CSS, unsafe_allow_html=True)
                chunks = retriever.search(question, top_k=TOP_K)
                with st.spinner(f"Reading the playbook's {len(PLAYBOOK)} sections and writing an answer. This usually takes 10 to 20 seconds…"):
                    turn = answer_turn(question, chunks)
            progress.empty()
            st.session_state.history.append(turn)
            render_answer(turn, fresh=True)
        show_question_first(turn_no)

    history = st.session_state.history
    if history and history[-1]["role"] == "user":
        # A click while an answer was being written stops that run. Ask before spending another call.
        st.caption("That answer was interrupted.")
        st.button("Ask it again", on_click=retry_last, key="resume")
    elif history:
        last = history[-1]
        if last["status"] == "error":
            st.button("Try again", on_click=retry_last, key="retry")
        asked = {t["content"] for t in history if t["role"] == "user"}
        used = last["cited"] or last["sources"]
        suggestions = follow_ups([c.source_path for c in used], asked, covered=last["status"] != "not_covered")
        # Don't offer "Keep exploring" after a safety answer, or when no answers are left.
        safety_only = last["cited"] and all(SAFETY_PAGE in c.source_path for c in last["cited"])
        if suggestions and last["status"] != "limited" and not safety_only:
            st.markdown('<h2 class="amp-section">Keep exploring</h2>', unsafe_allow_html=True)
            for i, q in enumerate(suggestions):
                st.button(q, key=f"next_{len(history)}_{i}", on_click=queue_question, args=(q,))
    if history:
        st.button("↺ Start over", on_click=start_over, key="reset")


def guides_page_body() -> None:
    guide = GUIDES.get(st.query_params.get("guide", ""))
    if guide:
        st.page_link(guides_page, label="← All guides")
        st.markdown(f'<h1 class="amp-title">{esc(guide.title)}</h1>', unsafe_allow_html=True)
        st.markdown(guide_markdown(guide, GUIDES, REPO_URL))
        st.markdown(f"[See this guide on GitHub]({source_link(guide.source_path)})")
        return
    st.markdown('<h1 class="amp-title">Guides and templates</h1>', unsafe_allow_html=True)
    if "guide" in st.query_params:
        st.info("I couldn't find that guide. Here's everything in the playbook.")
    for label, items in grouped(GUIDES):
        st.markdown(f'<h2 class="amp-section">{esc(label)}</h2>', unsafe_allow_html=True)
        cols = st.columns(2)
        for i, g in enumerate(items):
            cols[i % 2].page_link(guides_page, label=g.title, query_params={"guide": g.slug})


def about_page_body() -> None:
    st.markdown('<h1 class="amp-title">About</h1>', unsafe_allow_html=True)
    st.markdown(
        f"""I'm Saikat Ganguly, or Sai. I work in Agile delivery, and my background covers banking,
retirement and wealth, and eCommerce. I hold PMP, PMI-ACP, CSP-SM and SAFe RTE certifications.

This playbook is how I work: people first, then process, then outcomes for stakeholders.
Start with 5-3-5, my own limit on how much I talk in a one-to-one.

[Connect with me on LinkedIn]({LINKEDIN_URL})"""
    )
    st.page_link(guides_page, label="Read about 5-3-5", query_params={"guide": "5-3-5-relationship-framework"})
    st.markdown('<h2 class="amp-section">How this app works</h2>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="amp-step"><b>1 · The whole playbook.</b> Your question goes to a model on '
        f"<b>Nebius Token Factory</b> (<code>{esc(DEFAULT_MODEL)}</code>) with all "
        f"<b>{len(PLAYBOOK)}</b> sections, told to answer <i>only</i> from them and to cite them.</div>"
        f'<div class="amp-step"><b>2 · Checked citations.</b> Each citation is matched against the real '
        f"sections, so you can open the ones it used. If there's no answer, a local word search shows "
        f"the closest {TOP_K}.</div>"
        f'<div class="amp-step"><b>3 · Honest edges.</b> If the playbook doesn\'t cover your question, '
        f"it says so instead of improvising from general Agile knowledge.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"[The playbook on GitHub]({REPO_URL})  \n[This app's code]({APP_REPO_URL})")


ask_nav = st.Page(ask_page, title="Ask", default=True)
guides_page = st.Page(guides_page_body, title="Guides", url_path="guides")
about_page = st.Page(about_page_body, title="About", url_path="about")
page = st.navigation([ask_nav, guides_page, about_page], position="top")
if not st.session_state.get("motion", True):
    st.markdown(NO_MOTION_CSS, unsafe_allow_html=True)
page.run()

note = (
    "Written by AI from the playbook only, and it can still paraphrase loosely. Check the cited sources. · "
    if page is ask_nav else ""
)
st.markdown(
    f'<div class="amp-foot">{note}<a href="{APP_REPO_URL}" target="_blank" rel="noopener">View the code</a></div>',
    unsafe_allow_html=True,
)
_, middle, _ = st.columns([2, 1, 2])
middle.toggle("Animations", value=True, key="motion")
