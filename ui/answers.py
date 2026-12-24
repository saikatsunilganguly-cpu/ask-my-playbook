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


def visible_so_far(text: str) -> str:
    """What can be shown of a reply that is still arriving. The source list at
    the end is checked and shown separately, so it is held back, along with a
    last line that might be about to become its heading."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if _SOURCES_HEADER.match(line):
            if all(not ln.strip() or _LIST_ITEM.match(ln) or ln is lines[-1] for ln in lines[i + 1 :]):
                return "\n".join(lines[:i]).rstrip()
    if lines and not text.endswith("\n"):
        start = re.sub(r"[#*_\s]+", " ", lines[-1]).strip().casefold()
        if any(h.startswith(start) for h in ("sources:", "sections drawn on:", "sections used:", "sections i drew on:")):
            return "\n".join(lines[:-1]).rstrip()
    return text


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
