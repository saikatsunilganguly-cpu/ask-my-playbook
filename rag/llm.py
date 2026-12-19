"""Generation step: the one part of this app that spends Nebius Token
Factory credits (retrieval, above, is free and local).

Needs NEBIUS_API_KEY set in the environment. Get one at
https://tokenfactory.nebius.com — Token Factory's API is OpenAI-compatible,
so this is just the `openai` SDK pointed at a different base_url.

Note on base_url: Token Factory accounts can be provisioned in a specific
region (e.g. eu-south1), in which case the generic api.tokenfactory.nebius.com
host 404s and you need that region's host instead — check the sample code on
your account's API keys page if requests fail. Both the URL and the model are
overridable via env vars so this never needs a code change per account.
"""

from __future__ import annotations

import os

from .prompts import SYSTEM_PROMPT, build_user_prompt
from .retriever import RetrievedChunk

NEBIUS_BASE_URL = os.environ.get(
    "NEBIUS_BASE_URL", "https://api.tokenfactory.eu-south1.nebius.com/v1/"
)
DEFAULT_MODEL = os.environ.get("NEBIUS_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")


class NebiusNotConfigured(RuntimeError):
    pass


def _client():
    api_key = os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        raise NebiusNotConfigured(
            "NEBIUS_API_KEY is not set. Get a key at https://tokenfactory.nebius.com, "
            "then `export NEBIUS_API_KEY=...` (or add it to a .env file) before asking "
            "a question. Retrieval above this point needs no key at all."
        )
    from openai import OpenAI

    return OpenAI(base_url=NEBIUS_BASE_URL, api_key=api_key)


def answer_question(
    question: str,
    chunks: list[RetrievedChunk],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
) -> str:
    """Call Nebius Token Factory, grounded strictly in `chunks`."""
    client = _client()
    excerpts = [
        {
            "doc_title": c.doc_title,
            "section_heading": c.section_heading,
            "source_path": c.source_path,
            "text": c.text,
        }
        for c in chunks
    ]
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, excerpts)},
        ],
    )
    return response.choices[0].message.content
