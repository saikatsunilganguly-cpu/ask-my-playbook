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
.block-container {max-width: 780px; padding-top: 2.2rem; padding-bottom: 6rem;}
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer {visibility: hidden;}

.amp-hero {
  border-radius: 22px; padding: 2rem 1.9rem 1.6rem; margin-bottom: 1.1rem;
  background: linear-gradient(135deg, #EEF2FF 0%, #E0E7FF 45%, #F5F3FF 100%);
  border: 1px solid #E0E7FF;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 12px 32px -16px rgba(79,70,229,.35);
}
.amp-eyebrow {font-size:.78rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:#4F46E5;}
.amp-title {font-size:2.35rem; line-height:1.1; font-weight:800; margin:.35rem 0 .6rem; letter-spacing:-.02em; color:#0F172A;}
.amp-sub {font-size:1.05rem; color:#334155; line-height:1.55; max-width: 36rem;}
.amp-sub a {color:#4338CA; text-decoration:none; border-bottom:1px solid #C7D2FE;}
.amp-badges {display:flex; flex-wrap:wrap; gap:.5rem; margin-top:1.1rem;}
.amp-badge {font-size:.8rem; font-weight:500; padding:.28rem .7rem; border-radius:999px;
  background:#FFFFFF; color:#3730A3; border:1px solid #C7D2FE;}
.amp-section {font-size:.8rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase;
  color:#64748B; margin:1.4rem 0 .5rem;}

/* example question buttons */
div[data-testid="stButton"] > button {
  width:100%; text-align:left; justify-content:flex-start; border-radius:14px;
  border:1px solid #E2E8F0; background:#FFFFFF; color:#0F172A; padding:.7rem .95rem;
  font-weight:500; box-shadow:0 1px 2px rgba(15,23,42,.04);
  transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease;
}
div[data-testid="stButton"] > button:hover {
  border-color:#818CF8; box-shadow:0 6px 18px -8px rgba(79,70,229,.45); transform:translateY(-1px); color:#3730A3;
}

/* chat bubbles */
div[data-testid="stChatMessage"] {border-radius:18px; padding:1rem 1.1rem; margin-bottom:.8rem; border:1px solid #E2E8F0;}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {background:#EEF2FF; border-color:#E0E7FF;}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {background:#FFFFFF;
  box-shadow:0 1px 2px rgba(15,23,42,.04), 0 10px 28px -18px rgba(15,23,42,.25);}

/* provenance + sources */
.amp-prov {display:inline-flex; align-items:center; gap:.45rem; font-size:.78rem; color:#475569;
  background:#F1F5F9; border:1px solid #E2E8F0; padding:.25rem .65rem; border-radius:999px; margin-top:.35rem;}
.amp-dot {width:.5rem; height:.5rem; border-radius:50%; background:#22C55E; display:inline-block;}
.amp-prov code {background:transparent; padding:0; color:#0F172A; font-size:.78rem;}
.amp-src {display:block; text-decoration:none; padding:.6rem .8rem; margin:.4rem 0; border-radius:12px;
  background:#F8FAFC; border:1px solid #E2E8F0; color:#0F172A;}
.amp-src:hover {border-color:#818CF8; background:#EEF2FF;}
.amp-src-t {display:block; font-weight:600; font-size:.9rem; color:#0F172A;}
.amp-src-d {display:block; font-size:.78rem; color:#64748B;}
.amp-src, .amp-src:hover, .amp-srcs a {text-decoration:none !important;}
.amp-bar {display:block; height:4px; border-radius:4px; background:#E2E8F0; margin-top:.4rem; overflow:hidden;}
.amp-bar > span {display:block; height:100%; background:linear-gradient(90deg,#6366F1,#8B5CF6);}

.amp-foot {text-align:center; font-size:.78rem; color:#94A3B8; margin-top:2.2rem;}
.amp-foot a {color:#6366F1; text-decoration:none;}
section[data-testid="stSidebar"] {background:#F1F5F9;}
.amp-step {background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; padding:.7rem .85rem; margin-bottom:.6rem;
  font-size:.88rem; color:#334155; line-height:1.45;}
.amp-step b {color:#3730A3;}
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
