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

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlparse

from .prompts import SYSTEM_PROMPT, build_user_prompt
from .retriever import RetrievedChunk

NEBIUS_BASE_URL = os.environ.get(
    "NEBIUS_BASE_URL", "https://api.tokenfactory.eu-south1.nebius.com/v1/"
)
DEFAULT_MODEL = os.environ.get("NEBIUS_MODEL", "zai-org/GLM-5.4")
MAX_ANSWER_TOKENS = 4000  # a ceiling on cost; includes any reasoning the model does first
TIMEOUT_SECONDS = 60


log = logging.getLogger("ask_my_playbook")


class NebiusNotConfigured(RuntimeError):
    pass


@dataclass
class Answer:
    """The answer plus runtime evidence of where it came from. `model` is the
    name the API itself reported in its response, not the one we asked for."""

    text: str
    model: str
    requested_model: str
    host: str
    truncated: bool = False


def _client():
    api_key = os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        raise NebiusNotConfigured(
            "NEBIUS_API_KEY is not set. Get a key at https://tokenfactory.nebius.com, "
            "then `export NEBIUS_API_KEY=...` (or add it to a .env file) before asking "
            "a question. Retrieval above this point needs no key at all."
        )
    from openai import OpenAI

    return OpenAI(
        base_url=NEBIUS_BASE_URL, api_key=api_key, timeout=TIMEOUT_SECONDS, max_retries=1
    )


def answer_question(
    question: str,
    chunks: list[RetrievedChunk],
    model: str | None = None,
    temperature: float = 0.2,
) -> str:
    """Call Nebius Token Factory, grounded strictly in `chunks`."""
    return answer_with_meta(question, chunks, model, temperature).text


def answer_with_meta(
    question: str,
    chunks: list[RetrievedChunk],
    model: str | None = None,
    temperature: float = 0.2,
    on_text: Callable[[str], None] | None = None,
) -> Answer:
    """Same call as answer_question, but also returns which model and host
    actually served it (taken from the API response) and logs that.

    With `on_text`, the reply is streamed: `on_text` gets the whole text so far
    each time more arrives. It is still one call, with the same prompt."""
    model = model or DEFAULT_MODEL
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
    request = dict(
        model=model,
        temperature=temperature,
        max_tokens=MAX_ANSWER_TOKENS,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, excerpts)},
        ],
    )
    if on_text is None:
        response = client.chat.completions.create(**request)
        served = getattr(response, "model", None)
        text = response.choices[0].message.content
        finish = response.choices[0].finish_reason
    else:
        text, served, finish = _stream(client, request, on_text)
    served = served if isinstance(served, str) and served else "(not reported by API)"
    host = urlparse(NEBIUS_BASE_URL).netloc
    log.info("REPLY requested_model=%s served_model=%s host=%s", model, served, host)
    return Answer(
        text=text,
        model=served,
        requested_model=model,
        host=host,
        truncated=finish == "length",
    )


def _stream(client, request: dict, on_text: Callable[[str], None]) -> tuple[str, str | None, str]:
    text, served, finish = "", None, None
    stream = client.chat.completions.create(stream=True, **request)
    try:
        for event in stream:
            served = served or getattr(event, "model", None)
            for choice in event.choices[:1]:
                finish = choice.finish_reason or finish
                # Any reasoning the model does first arrives in another field and isn't shown.
                if choice.delta and choice.delta.content:
                    text += choice.delta.content
                    on_text(text)
    finally:
        stream.close()  # also when the visitor moves on, so the model stops writing
    if finish is None:
        raise ConnectionError("the reply stopped before it was finished")
    return text, served, finish
