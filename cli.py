#!/usr/bin/env python3
"""Terminal chat for Ask My Playbook — fastest way to try it.

    export NEBIUS_API_KEY=...
    python cli.py
"""

from __future__ import annotations

from rag.llm import NebiusNotConfigured, answer_question
from rag.retriever import DEFAULT_TOP_K as TOP_K, Retriever



def main() -> None:
    print("Ask My Playbook — a chatbot over Saikat's Scrum-Master-Playbook repo.")
    retriever = Retriever()
    print(f"Retrieval backend: {retriever.backend} ({len(retriever.metadata)} chunks loaded)")
    print("Type a question, or 'exit' to quit.\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        chunks = retriever.search(question, top_k=TOP_K)
        print("\nClosest sections by wording:")
        for c in chunks:
            print(f"  - {c.doc_title} > {c.section_heading}  (score {c.score:.2f})")

        try:
            answer = answer_question(question, retriever.all_sections())
        except NebiusNotConfigured as e:
            print(f"\n[generation skipped] {e}\n")
            continue

        print(f"\n{answer}\n")


if __name__ == "__main__":
    main()
