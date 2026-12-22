"""Presentation helpers for a finished answer. Pure functions, no Streamlit.

Nothing here rewrites what the model said. The one thing removed from the text
is a trailing source list whose every line matches a retrieved section, because
the UI shows those sections itself. Anything unexpected is left in place.
"""

from __future__ import annotations

import re

_SOURCES_HEADER = re.compile(
    r"^\s*(?:#+\s*)?[*_]*\s*(?:sources|sections (?:drawn on|used|i drew on))\s*[*_]*\s*:?\s*[*_]*\s*$",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
NOT_COVERED_OPENING = "the playbook doesn't cover that"


def label_of(chunk) -> str:
    return f"{chunk.doc_title} > {chunk.section_heading}"


def _norm(text: str) -> str:
    return " ".join(text.replace("’", "'").replace("›", ">").split()).casefold()


def _match(line: str, chunks):
    cleaned = _LIST_ITEM.sub("", line).strip().strip("*_\"'`").rstrip(".;,").strip()
    for c in chunks:
        label = _norm(label_of(c))
        if _norm(cleaned) in (label, f"{label} ({_norm(c.source_path)})"):
            return c
    return None


def split_citations(text: str, chunks) -> tuple[str, list, bool]:
    """Return (body, cited_chunks, has_unmatched_citations)."""
    lines = text.rstrip().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if _SOURCES_HEADER.match(lines[i]):
            break
    else:
        return text.strip(), [], False

    entries = [ln for ln in lines[i + 1 :] if ln.strip()]
    matches = [_match(ln, chunks) for ln in entries]
    cited, seen = [], set()
    for c in matches:
        if c is not None and c.chunk_id not in seen:
            seen.add(c.chunk_id)
            cited.append(c)
    body = "\n".join(lines[:i]).strip()
    if not entries or not body or any(m is None for m in matches):
        return text.strip(), cited, any(m is None for m in matches)
    return body, cited, False


def is_not_covered(body: str) -> bool:
    return _norm(body.lstrip(" *_>#\"")).startswith(NOT_COVERED_OPENING)


def to_blocks(body: str) -> list[str]:
    """Split into paragraph-sized blocks for the staggered reveal. Lists and
    fenced code stay whole so markdown renders exactly as it would in one go."""
    blocks: list[str] = []
    current: list[str] = []
    fenced = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not line.strip() and not fenced:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))

    merged: list[str] = []
    for block in blocks:
        continues_list = merged and (
            block.startswith(("  ", "\t"))
            or (_LIST_ITEM.match(block) and _LIST_ITEM.match(merged[-1]))
        )
        if continues_list:
            merged[-1] += "\n\n" + block
        else:
            merged.append(block)
    return merged


def section_markdown(chunk, repo_url: str) -> str:
    """A playbook section, tidied for reading inside an expander."""
    folder = chunk.source_path.rpartition("/")[0]

    def absolute(m: re.Match) -> str:
        target = m.group(1)
        parts = folder.split("/") if folder else []
        for piece in target.split("/"):
            if piece == "..":
                parts = parts[:-1]
            elif piece != ".":
                parts.append(piece)
        return f"]({repo_url}/blob/main/{'/'.join(parts)})"

    text = re.sub(
        r"```mermaid.*?```", "*(Diagram: see the full file on GitHub.)*", chunk.text, flags=re.DOTALL
    )
    text = re.sub(r"(?m)^#{1,6}\s+(.*)$", r"**\1**", text)
    return re.sub(r"\]\((?!https?://|#|mailto:)([^)\s]+)\)", absolute, text)
