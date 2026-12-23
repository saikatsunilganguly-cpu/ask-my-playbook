"""Splits the vendored Scrum-Master-Playbook markdown into section-level chunks.

Each chunk keeps enough metadata to cite exactly where an answer came from:
the source file path (relative to the playbook repo) and the H1/H2 heading
trail, so a response can say e.g. "Psychological Safety > How I build it".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    source_path: str  # path relative to the playbook repo root, e.g. practices/02-psychological-safety.md
    doc_title: str  # the file's H1
    section_heading: str  # the H2 this chunk sits under (or doc_title if none)
    text: str  # the raw markdown of that section, heading line included

    def as_dict(self) -> dict:
        return asdict(self)


# Closing sections that repeat, with the same headings, at the end of many guides.
# Left as separate tiny chunks, each one carries the document title and so outranks
# the real content for almost any question about that guide (e.g. "Retrospectives >
# Foundation" beating "Retrospectives > My retro rules"). They are merged into one
# chunk per file instead; the source markdown is untouched.
TAIL_HEADINGS = {"What I watch out for", "How I know it's working", "Foundation", "Where this comes from"}
TAIL_MERGED_HEADING = "Watch-outs, success signs and foundation"

_H1 = re.compile(r"^#\s+(.*)$")
_H2 = re.compile(r"^##\s+(.*)$")


def chunk_markdown_file(path: Path, repo_root: Path) -> list[Chunk]:
    """Split one markdown file into H2-level chunks.

    A file with no H2 headings becomes a single chunk (several of the
    templates are short enough that splitting further would lose context).
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    doc_title = path.stem
    for line in lines:
        m = _H1.match(line)
        if m:
            doc_title = m.group(1).strip()
            break

    rel_path = path.relative_to(repo_root).as_posix()

    # Find H2 boundaries.
    boundaries: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        m = _H2.match(line)
        if m:
            boundaries.append((i, m.group(1).strip()))

    chunks: list[Chunk] = []

    if not boundaries:
        body = "\n".join(lines).strip()
        if body:
            chunks.append(
                Chunk(
                    chunk_id=f"{rel_path}#0",
                    source_path=rel_path,
                    doc_title=doc_title,
                    section_heading=doc_title,
                    text=body,
                )
            )
        return chunks

    # Anything before the first H2 (the H1 + intro paragraph) becomes its
    # own small "overview" chunk, folded into the first section if trivial.
    intro = "\n".join(lines[: boundaries[0][0]]).strip()

    for idx, (start, heading) in enumerate(boundaries):
        end = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(lines)
        section_text = "\n".join(lines[start:end]).strip()
        if idx == 0 and intro:
            section_text = f"{intro}\n\n{section_text}"
        chunks.append(
            Chunk(
                chunk_id=f"{rel_path}#{idx}",
                source_path=rel_path,
                doc_title=doc_title,
                section_heading=heading,
                text=section_text,
            )
        )

    return _merge_tail_sections(chunks)


def _merge_tail_sections(chunks: list[Chunk]) -> list[Chunk]:
    merged: list[Chunk] = []
    for c in chunks:
        if c.section_heading in TAIL_HEADINGS:
            prev = merged[-1] if merged else None
            if prev is not None and prev.section_heading == TAIL_MERGED_HEADING:
                prev.text = f"{prev.text}\n\n{c.text}"
            else:
                merged.append(
                    Chunk(c.chunk_id, c.source_path, c.doc_title, TAIL_MERGED_HEADING, c.text)
                )
        else:
            merged.append(c)
    return merged


def chunk_repo(repo_root: Path, exclude: tuple[str, ...] = ("README.md",)) -> list[Chunk]:
    """Chunk every .md file under repo_root (recursively), sorted for determinism.

    `exclude` skips navigational files by default: the playbook's top-level
    README is a table of contents (every practice name + a one-line blurb),
    so its chunks score a shallow match against almost any question and
    crowd out the specific section that actually answers it. It stays in the
    vendored copy for anyone browsing the source, just not in the index.
    `interview/` is left out too: it is how I describe my practice, not guidance.
    """
    all_chunks: list[Chunk] = []
    for path in sorted(repo_root.rglob("*.md")):
        if path.name in exclude or path.relative_to(repo_root).parts[0] == "interview":
            continue
        all_chunks.extend(chunk_markdown_file(path, repo_root))
    return all_chunks
