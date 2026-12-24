"""The notebook the app is presented in: cover, tabs, page and the ink writer.

Layout hooks are the `key=` names on Streamlit containers, which Streamlit
documents as CSS classes (`st-key-<name>`). The look itself is in notebook.css.
"""

from __future__ import annotations

import html
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
OWNER = "Saikat Ganguly"
ROLES = ("Scrum Master", "Agile Delivery Manager")

_ink = st.components.v2.component(
    "playbook_ink",
    html='<div class="nb-ink-root"></div>',
    js=(HERE / "ink.js").read_text(encoding="utf-8"),
    isolate_styles=False,  # it is part of the page, so it shares the page's type and rules
)


# On a phone wide tables slide sideways, so keyboards need to be able to reach them.
_TABLES = """<script>
(() => {
  const reach = () => document.querySelectorAll(".st-key-page table").forEach((t) => {
    if (t.scrollWidth > t.clientWidth) t.tabIndex = 0;
  });
  [300, 1200].forEach((ms) => setTimeout(reach, ms));
  if (!window.playbookTables) document.addEventListener("click", () => setTimeout(reach, 500));
  window.playbookTables = true;
})();
</script>"""


def styles() -> None:
    st.html(HERE / "notebook.css")


def reachable_tables() -> None:
    st.html(_TABLES, unsafe_allow_javascript=True)


def no_motion() -> None:
    st.markdown("<style>* {animation:none !important; transition:none !important;}</style>", unsafe_allow_html=True)


@contextmanager
def notebook(tabs):
    """The open book. `tabs` is [(page, label, is_current)]. Yields inside the page."""
    with st.container(key="book", gap=None):
        with st.container(key="cover", gap=None):
            st.html(
                f'<p class="nb-owner">{html.escape(OWNER)}</p>'
                f'<p class="nb-role">{"".join(f"<span>{html.escape(r)}</span> " for r in ROLES)}</p>'
            )
        with st.container(key="back", gap=None):
            with st.container(key="tabs", gap=None):
                for page, label, current in tabs:
                    with st.container(key=f"tab_{label.lower()}{'_current' if current else ''}", gap=None):
                        st.page_link(page, label=label)
            with st.container(key="page", gap=None):
                yield
                reachable_tables()


@contextmanager
def card(title: str):
    """The card tucked into the cover pocket. On a small screen it sits on the page."""
    with st.container(key="card", gap=None):
        st.markdown(f'<h2 class="nb-h">{html.escape(title)}</h2>', unsafe_allow_html=True)
        yield


def heading(text: str, space_above: bool = False) -> None:
    extra = " nb-air" if space_above else ""
    st.markdown(f'<h2 class="nb-h{extra}">{html.escape(text)}</h2>', unsafe_allow_html=True)


def title(text: str) -> None:
    st.markdown(f'<h1 class="nb-q">{html.escape(text)}</h1>', unsafe_allow_html=True)
    st.html('<div class="nb-rule nb-plain"></div>')


def small(text: str) -> None:
    """A side note, a size down from the answer."""
    st.markdown(f'<p class="nb-small nb-gap">{html.escape(text)}</p>', unsafe_allow_html=True)


def folio(number: int | str) -> None:
    st.html(f'<p class="nb-folio"><span class="nb-sr">Page </span>{html.escape(str(number))}</p>')


def write(run: str, question: str, text: str = "", *, live: bool, motion: bool, waiting: str = "") -> None:
    """Put a question and answer on the page. With `live`, the text comes from `Feed`."""
    _ink(
        key=f"ink_{run}",
        data={
            "id": run, "question": question, "text": text, "live": live,
            "motion": motion, "waiting": waiting, "feed": f"feed_{run}",
        },
    )


class Feed:
    """Hands streamed text to the ink writer. A component is remounted when its data
    changes, which would restart the writing, so the text goes in a hidden element."""

    def __init__(self, run: str):
        self._slot = st.container(key=f"feed_{run}", gap=None).empty()

    def send(self, text: str, done: bool = False) -> None:
        state = "done" if done else "writing"
        self._slot.html(f'<div hidden data-state="{state}">{html.escape(text)}</div>')
