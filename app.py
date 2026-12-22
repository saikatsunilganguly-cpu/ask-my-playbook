"""Ask My Playbook — Streamlit chat UI.

Run locally:
    export NEBIUS_API_KEY=...
    streamlit run app.py

Deploy: Streamlit Community Cloud, with NEBIUS_API_KEY in the app's Secrets
(see README.md). The key is never committed.
"""

from __future__ import annotations

import html
import logging

import streamlit as st

from rag.llm import DEFAULT_MODEL, NebiusNotConfigured, answer_with_meta
from rag.retriever import DEFAULT_TOP_K as TOP_K, Retriever

st.set_page_config(
    page_title="Ask My Playbook",
    page_icon="📘",
    layout="centered",
    initial_sidebar_state="collapsed",
)

REPO_URL = "https://github.com/saikatsunilganguly-cpu/Scrum-Master-Playbook"
APP_REPO_URL = "https://github.com/saikatsunilganguly-cpu/ask-my-playbook"

EXAMPLES = [
    ("🔁", "How do you run a retrospective?"),
    ("🗓️", "How do you run sprint planning?"),
    ("🤝", "How do you run a one-to-one?"),
    ("📣", "How do you run a sprint review?"),
    ("🚨", "What is your escalation path?"),
    ("🎧", "Is 5-3-5 the length of the meeting?"),
]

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
.block-container {max-width: 800px; padding-top: 2rem; padding-bottom: 6rem;}
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer {visibility: hidden;}
@keyframes amp-rise {from {opacity:0; transform:translateY(14px);} to {opacity:1; transform:none;}}
@keyframes amp-flow {0% {background-position:0% 50%;} 100% {background-position:200% 50%;}}
@keyframes amp-pulse {0%,100% {box-shadow:0 0 0 0 rgba(52,211,153,.6);} 50% {box-shadow:0 0 0 6px rgba(52,211,153,0);}}
.amp-hero {position:relative; border-radius:28px; padding:2.4rem 2.2rem 2rem; margin-bottom:1.3rem; overflow:hidden;
  background:linear-gradient(160deg, rgba(255,255,255,.08), rgba(255,255,255,.02));
  border:1px solid rgba(255,255,255,.14); backdrop-filter:blur(14px);
  box-shadow:0 30px 80px -30px rgba(124,58,237,.6), inset 0 1px 0 rgba(255,255,255,.18); animation:amp-rise .7s ease both;}
.amp-eyebrow {display:inline-block; font-size:.75rem; font-weight:600; letter-spacing:.14em; text-transform:uppercase;
  color:#C4B5FD; background:rgba(139,92,246,.18); border:1px solid rgba(167,139,250,.35); padding:.3rem .75rem; border-radius:999px;}
.amp-title {font-size:3.1rem; line-height:1.05; font-weight:800; margin:.9rem 0 .8rem; letter-spacing:-.035em;
  background:linear-gradient(90deg,#fff,#A78BFA,#22D3EE,#F472B6,#fff); background-size:200% auto;
  -webkit-background-clip:text; background-clip:text; color:transparent; animation:amp-flow 7s linear infinite;}
.amp-sub {font-size:1.08rem; color:#CBD5E1; line-height:1.6; max-width:36rem;}
.amp-sub b {color:#fff;}
.amp-sub a {color:#67E8F9; text-decoration:none; border-bottom:1px solid rgba(103,232,249,.4);}
.amp-badges {display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.4rem;}
.amp-badge {font-size:.82rem; font-weight:500; padding:.38rem .85rem; border-radius:999px;
  background:rgba(255,255,255,.07); color:#E2E8F0; border:1px solid rgba(255,255,255,.16);}
.amp-section {font-size:.78rem; font-weight:600; letter-spacing:.14em; text-transform:uppercase; color:#94A3B8;
  margin:1.6rem 0 .6rem; animation:amp-rise .9s ease both;}
div[data-testid="stButton"] > button {width:100%; text-align:left; justify-content:flex-start; border-radius:16px; padding:.85rem 1.05rem;
  color:#E2E8F0; font-weight:500; background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.12);
  backdrop-filter:blur(8px); animation:amp-rise .8s ease both;
  transition:transform .18s ease, border-color .18s ease, box-shadow .18s ease, background .18s ease;}
div[data-testid="stButton"] > button:hover {transform:translateY(-3px) scale(1.015); color:#fff; border-color:rgba(167,139,250,.8);
  background:linear-gradient(135deg, rgba(124,58,237,.35), rgba(6,182,212,.25));
  box-shadow:0 14px 34px -12px rgba(124,58,237,.8), 0 0 0 1px rgba(167,139,250,.4);}
div[data-testid="stButton"] > button:active {transform:scale(.99);}
div[data-testid="stChatMessage"] {border-radius:22px; padding:1.1rem 1.25rem; margin-bottom:.9rem; color:#E2E8F0;
  border:1px solid rgba(255,255,255,.1); animation:amp-rise .5s ease both;}
div[data-testid="stChatMessage"] p, div[data-testid="stChatMessage"] li {color:#E2E8F0;}
div[data-testid="stChatMessage"] strong {color:#fff;}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
  background:linear-gradient(135deg, rgba(124,58,237,.35), rgba(99,102,241,.2)); border-color:rgba(167,139,250,.35);}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
  background:linear-gradient(160deg, rgba(255,255,255,.075), rgba(255,255,255,.03)); backdrop-filter:blur(12px);
  box-shadow:0 24px 60px -30px rgba(6,182,212,.45), inset 0 1px 0 rgba(255,255,255,.12);}
.amp-prov {display:inline-flex; align-items:center; gap:.5rem; font-size:.78rem; color:#CBD5E1;
  background:rgba(52,211,153,.08); border:1px solid rgba(52,211,153,.3); padding:.28rem .75rem; border-radius:999px; margin:.4rem 0;}
.amp-dot {width:.5rem; height:.5rem; border-radius:50%; background:#34D399; display:inline-block; animation:amp-pulse 2s infinite;}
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
.amp-foot {text-align:center; font-size:.78rem; color:#64748B; margin-top:2.2rem;}
.amp-foot a {color:#67E8F9; text-decoration:none;}
section[data-testid="stSidebar"] {background:rgba(10,14,30,.92); border-right:1px solid rgba(255,255,255,.08);}
section[data-testid="stSidebar"] * {color:#CBD5E1;}
section[data-testid="stSidebar"] h3 {color:#fff;}
.amp-step {background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1); border-radius:14px;
  padding:.8rem .95rem; margin-bottom:.65rem; font-size:.88rem; line-height:1.5;}
.amp-step b {color:#C4B5FD;} .amp-step code {color:#67E8F9; background:transparent;}
@media (max-width:640px) {.amp-prov {display:flex; flex-wrap:wrap; border-radius:14px; max-width:100%; gap:.15rem .45rem;} .amp-prov code {white-space:normal; overflow-wrap:anywhere;} .amp-title {font-size:2.2rem;} .amp-hero {padding:1.7rem 1.3rem;}}
@media (prefers-reduced-motion: reduce) {* {animation:none !important; transition:none !important;}}
</style>
"""


@st.cache_resource
def get_retriever() -> Retriever:
    return Retriever()


def source_link(source_path: str) -> str:
    return f"{REPO_URL}/blob/main/{source_path}"


def esc(x: object) -> str:
    return html.escape(str(x), quote=True)


def render_sources(chunks) -> None:
    """Retrieved sections as linked cards with a relevance bar."""
    top = max((c.score for c in chunks), default=0) or 1.0
    cards = []
    for c in chunks:
        width = max(4, int(100 * max(c.score, 0) / top))
        cards.append(
            f'<a class="amp-src" href="{esc(source_link(c.source_path))}" target="_blank" rel="noopener">'
            f'<span class="amp-src-t">{esc(c.doc_title)} › {esc(c.section_heading)}</span>'
            f'<span class="amp-src-d">{esc(c.source_path)} · relevance {c.score:.2f}</span>'
            f'<span class="amp-bar"><span style="width:{width}%"></span></span></a>'
        )
    with st.expander(f"📚 Sources · {len(chunks)} playbook sections", expanded=False):
        st.markdown(f'<div class="amp-srcs">{"".join(cards)}</div>', unsafe_allow_html=True)


def provenance_html(model: str, host: str) -> str:
    return (
        f'<div class="amp-prov"><span class="amp-dot"></span>'
        f"Answered by <code>{esc(model)}</code> via <code>{esc(host)}</code></div>"
    )


st.markdown(CSS, unsafe_allow_html=True)
retriever = get_retriever()

with st.sidebar:
    st.markdown("### How this works")
    st.markdown(
        f'<div class="amp-step"><b>1 · Retrieval.</b> Your question is matched locally '
        f"(<code>{esc(retriever.backend)}</code>, no API call, no cost) against "
        f"<b>{len(retriever.metadata)}</b> section-level chunks of the playbook.</div>"
        f'<div class="amp-step"><b>2 · Generation.</b> The top-{TOP_K} matching sections go to a model '
        f"on <b>Nebius Token Factory</b> (<code>{esc(DEFAULT_MODEL)}</code>), told to answer "
        f"<i>only</i> from those sections and to cite them.</div>"
        f'<div class="amp-step"><b>3 · Honest edges.</b> If the playbook doesn\'t cover your question, '
        f"it says so instead of improvising from general Agile knowledge.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"[Scrum-Master-Playbook (the source)]({REPO_URL})  \n[This app's code]({APP_REPO_URL})")

if "history" not in st.session_state:
    st.session_state.history = []


def queue_example(q: str) -> None:
    st.session_state["pending_q"] = q


typed = st.chat_input("Ask a Scrum Master or Agile delivery question…")
question = typed or st.session_state.pop("pending_q", None)

if not st.session_state.history and not question:
    st.markdown(
        f"""
<div class="amp-hero">
  <div class="amp-eyebrow">Scrum Master · Agile Delivery</div>
  <div class="amp-title">Ask My Playbook</div>
  <div class="amp-sub">Interview my delivery playbook. Every answer comes <b>only</b> from what
  <a href="{REPO_URL}" target="_blank" rel="noopener">I've actually written</a>, with the exact
  section cited. If the playbook doesn't cover it, it says so.</div>
  <div class="amp-badges">
    <span class="amp-badge">📚 {len(retriever.metadata)} sections</span>
    <span class="amp-badge">🔎 Cited answers</span>
    <span class="amp-badge">🙅 No guessing</span>
  </div>
</div>
<div class="amp-section">Try asking</div>
""",
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, (icon, q) in enumerate(EXAMPLES):
        cols[i % 2].button(f"{icon}  {q}", key=f"ex{i}", on_click=queue_example, args=(q,))

for turn in st.session_state.history:
    with st.chat_message(turn["role"], avatar="📘" if turn["role"] == "assistant" else "🙂"):
        st.markdown(turn["content"])
        if turn.get("provenance"):
            st.markdown(turn["provenance"], unsafe_allow_html=True)
        if turn["role"] == "assistant" and turn.get("sources"):
            render_sources(turn["sources"])

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🙂"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="📘"):
        provenance = ""
        with st.spinner("Searching the playbook and writing an answer…"):
            chunks = retriever.search(question, top_k=TOP_K)
            try:
                result = answer_with_meta(question, chunks)
                answer = result.text
                provenance = provenance_html(result.model, result.host)
            except NebiusNotConfigured as e:
                answer = (
                    "Generation isn't configured in this session: "
                    f"{e}\n\nBut retrieval still ran, so here's what matched:"
                )
            except Exception as e:  # API/network failure: show a clean message, never a traceback
                logging.getLogger("ask_my_playbook").exception("generation failed")
                answer = (
                    f"Generation failed (`{type(e).__name__}`). Retrieval still ran, so the "
                    "sections that matched your question are listed below. "
                    "Check the app's model name, endpoint and API key settings."
                )
        st.markdown(answer)
        if provenance:
            st.markdown(provenance, unsafe_allow_html=True)
        render_sources(chunks)

    st.session_state.history.append(
        {"role": "assistant", "content": answer, "sources": chunks, "provenance": provenance}
    )

st.markdown(
    f'<div class="amp-foot">Answers are generated only from the playbook and can still paraphrase loosely. '
    f'Check the cited sources. · <a href="{APP_REPO_URL}" target="_blank" rel="noopener">View the code</a></div>',
    unsafe_allow_html=True,
)
