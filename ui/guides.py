"""The playbook as pages you can browse. Pure functions, no Streamlit.

Guides are read from the same markdown the AI is given, so there is one source
of truth. A guide is only ever looked up by name in this list; a value from the
address bar is never used as a file path.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import Path

GROUPS = (
    ("Run an event", ("05-", "06-", "09-", "10-", "11-")),
    ("Look after people", ("5-3-5-relationship", "01-", "02-", "03-", "07-", "12-")),
    ("Work with the group", ("04-", "08-", "leadership-principles")),
    ("Deliver and improve", ("14-", "15-", "16-", "17-")),
    ("Scrum essentials", ("13-",)),
)
TEMPLATES = "Templates"


@dataclass(frozen=True)
class Guide:
    slug: str
    title: str
    group: str
    source_path: str
    body: str  # markdown without the title line


def _group(source_path: str) -> str:
    if source_path.startswith("templates/"):
        return TEMPLATES
    name = source_path.rpartition("/")[2]
    for label, prefixes in GROUPS:
        if name.startswith(prefixes):
            return label
    return "More"


def load_guides(root: Path) -> dict[str, Guide]:
    guides = {}
    for folder in ("practices", "frameworks", "templates"):
        for path in sorted((root / folder).glob("*.md")):
            title, _, body = path.read_text(encoding="utf-8").partition("\n")
            rel = path.relative_to(root).as_posix()
            slug = re.sub(r"^\d\d-", "", path.stem)
            if slug in guides:
                raise ValueError(f"two guides share the name {slug!r}")
            guides[slug] = Guide(slug, title.lstrip("# ").strip(), _group(rel), rel, body.strip())
    return guides


def grouped(guides: dict[str, Guide]) -> list[tuple[str, list[Guide]]]:
    order = [label for label, _ in GROUPS] + ["More", TEMPLATES]
    found = [(label, [g for g in guides.values() if g.group == label]) for label in order]
    return [(label, items) for label, items in found if items]


def slug_for(source_path: str, guides: dict[str, Guide]) -> str | None:
    return next((g.slug for g in guides.values() if g.source_path == source_path), None)


def guide_markdown(guide: Guide, guides: dict[str, Guide], repo_url: str) -> str:
    """The guide's text, with links between guides pointing at pages in the app."""
    blob = f"{repo_url}/blob/main"
    text = re.sub(
        r"```mermaid.*?```",
        f"[View the diagram on GitHub]({blob}/{guide.source_path})",
        guide.body,
        flags=re.DOTALL,
    )
    folder = posixpath.dirname(guide.source_path)

    def link(m: re.Match) -> str:
        target = posixpath.normpath(posixpath.join(folder, m.group(1)))
        slug = slug_for(target, guides)
        return f"](/guides?guide={slug})" if slug else f"]({blob}/{target})"

    return re.sub(r"\]\((?!https?://|#|mailto:)([^)\s]+)\)", link, text)
