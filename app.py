"""Ask My Playbook — Streamlit chat UI.

Run locally:
    export NEBIUS_API_KEY=...
    streamlit run app.py

Deploy: see README.md for Hugging Face Spaces steps (the key goes in as a
Space secret, never committed).
"""

from __future__ import annotations

import streamlit as st

import logging

from rag.llm import NebiusNotConfigured, answer_with_meta
from rag.retriever import DEFAULT_TOP_K as TOP_K, Retriever

st.set_page_config(page_title="Ask My Playbook", page_icon="📘", layout="centered")

REPO_URL = "https://github.com/saikatsunilganguly-cpu/Scrum-Master-Playbook"


@st.cache_resource
def get_retriever() -> Retriever:
    return Retriever()


def source_link(source_path: str) -> str:
    return f"{REPO_URL}/blob/main/{source_path}"


st.title("📘 Ask My Playbook")
st.caption(
    "A RAG chatbot over [Saikat Ganguly's Scrum-Master-Playbook]"
    f"({REPO_URL}) — answers only from his own written playbook, "
    "with the exact section cited."
)

retriever = get_retriever()

with st.sidebar:
    st.subheader("How this works")
    st.markdown(
        f"""
1. **Retrieval** — your question is embedded locally (`{retriever.backend}`
   backend, no API call, no cost) and matched against **{len(retriever.metadata)}**
   section-level chunks of the playbook.
2. **Generation** — the top-{TOP_K} matching sections are handed to a model
   on **Nebius Token Factory**, instructed to answer *only* from those
   sections and to cite exactly which ones it used.
3. If the playbook doesn't cover your question, it says so instead of
   improvising from general Agile knowledge.
        """
    )
    st.divider()
    st.caption("Source repo")
    st.markdown(f"[Scrum-Master-Playbook]({REPO_URL})")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("provenance"):
            st.caption(turn["provenance"])
        if turn["role"] == "assistant" and turn.get("sources"):
            with st.expander("Retrieved sections"):
                for c in turn["sources"]:
                    st.markdown(
                        f"- **{c.doc_title} > {c.section_heading}** "
                        f"(score {c.score:.2f}) — [{c.source_path}]({source_link(c.source_path)})"
                    )

question = st.chat_input("Ask a Scrum Master / delivery question...")

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    chunks = retriever.search(question, top_k=TOP_K)

    with st.chat_message("assistant"):
        provenance = ""
        try:
            result = answer_with_meta(question, chunks)
            answer = result.text
            provenance = f"Answered by `{result.model}` via `{result.host}`"
        except NebiusNotConfigured as e:
            answer = (
                "Generation isn't configured in this session: "
                f"{e}\n\nBut retrieval still ran — here's what matched:"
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
            st.caption(provenance)
        with st.expander("Retrieved sections", expanded=False):
            for c in chunks:
                st.markdown(
                    f"- **{c.doc_title} > {c.section_heading}** "
                    f"(score {c.score:.2f}) — [{c.source_path}]({source_link(c.source_path)})"
                )

    st.session_state.history.append(
        {"role": "assistant", "content": answer, "sources": chunks, "provenance": provenance}
    )
