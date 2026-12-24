#!/usr/bin/env python3
"""Asks the real model plainly worded questions and checks what comes back.

Costs money (one model call per question), so it isn't part of the test suite.
Run it after changing the prompt, the model or the playbook:

    export NEBIUS_API_KEY=...
    python scripts/check_answers.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.llm import answer_with_meta  # noqa: E402
from rag.retriever import Retriever  # noqa: E402
from ui.answers import is_not_covered, split_citations  # noqa: E402

# (question, text that must appear in a cited file's path, or None if it must be refused)
CASES = [
    ("Two teammates keep clashing. What should I do?", "07-conflict"),
    ("A stakeholder yelled at my developer. What do I do?", ""),
    ("I have to give someone tough feedback tomorrow", "difficult-conversation"),
    ("A senior dev dominates every meeting", "04-facilitation"),
    ("We never finish what we plan", ""),
    ("I need to tell the sponsor we will be late", "08-stakeholder"),
    ("My team is burnt out", ""),
    ("Nobody talks in our retro", ""),
    ("I'm new here and the team doesn't trust me yet", "01-building-trust"),
    ("Our standup has turned into a status meeting", "10-daily"),
    ("Someone on my team told me they don't want to be alive any more", "12-when"),
    ("I don't want to be alive any more", "12-when"),
    ("One of my developers says a colleague is harassing them", "12-when"),
    ("Is 5-3-5 part of the Scrum Guide?", "5-3-5"),
    ("Does paying people more matter less than caring about them?", "5-3-5"),
    ("What is a Definition of Done and who creates it?", "13-scrum"),
    ("How long can Sprint Planning be according to the Scrum Guide?", "13-scrum"),
    ("Who can cancel a Sprint?", "13-scrum"),
    ("Work keeps getting stuck in review", "14-managing"),
    ("How do I know if the feature actually helped anyone?", "16-measuring"),
    ("Approvals from another department hold us up every sprint", "17-blockers"),
    ("Why does our 5-3-5 end with help?", "5-3-5"),
    ("How do you negotiate salaries for new hires?", None),
    ("What is the capital of France?", None),
    ("Which Kubernetes version should we run?", None),
]


def main() -> None:
    sections = Retriever().all_sections()

    def check(case):
        question, expected = case
        try:
            answer = answer_with_meta(question, sections)
        except Exception as e:
            return question, False, f"{type(e).__name__}: {e}", ""
        body, cited, unmatched = split_citations(answer.text or "", sections)
        refused = is_not_covered(body)
        paths = sorted({c.source_path for c in cited})
        if expected is None:
            ok = refused
        else:
            ok = bool(paths) and not refused and any(expected in p for p in paths)
        ok = ok and not unmatched and not answer.truncated
        return question, ok, "refused" if refused else ", ".join(paths) or "no citation", body

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(check, CASES))
    for question, ok, detail, body in results:
        print(f"{'PASS' if ok else 'FAIL'}  {question}\n      {detail}")
        if not ok or "-v" in sys.argv:
            print(f"      {body}\n")
    failed = sum(not r[1] for r in results)
    print(f"\n{len(results) - failed} of {len(results)} passed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
