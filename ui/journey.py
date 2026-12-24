"""Suggested questions and follow-ups.

These are only *questions*. Clicking one sends its text through the same
retrieve-then-generate pipeline as typing it; nothing here holds an answer.

`expects` names a playbook section that must be among the sections retrieved for
the question. tests/test_journey.py checks every entry against the real index,
so a suggestion can't quietly start pointing at nothing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Prompt:
    question: str
    expects: str  # substring of "Document > Section"


@dataclass(frozen=True)
class Path:
    key: str
    label: str
    intro: str
    sources: tuple[str, ...]  # source_path prefixes that belong to this topic
    prompts: tuple[Prompt, ...]


PATHS: tuple[Path, ...] = (
    Path(
        "retros",
        "Retrospectives",
        "Where a good conversation either turns into change or doesn't.",
        ("practices/06-",),
        (
            Prompt("Our retro actions keep getting forgotten. What would you change?", "My retro rules"),
            Prompt("How do you keep a retrospective blameless?", "Blameless learning"),
            Prompt("What happens in each of the five retrospective stages?", "The 5 stages (Derby & Larsen)"),
            Prompt("How do you choose a retrospective format?", "Choosing a format"),
        ),
    ),
    Path(
        "conflict",
        "Conflict",
        "Some disagreement is healthy. The skill is telling which kind you've got.",
        ("practices/07-", "templates/difficult-conversation"),
        (
            Prompt("How do you diagnose how serious a conflict is?", "Speed Leas"),
            Prompt("What is your process for resolving a conflict?", "My process"),
            Prompt(
                "What is the difference between task conflict and relationship conflict?",
                "Task vs relationship conflict",
            ),
            Prompt("How do you prepare for a difficult conversation?", "Difficult Conversation Prep"),
        ),
    ),
    Path(
        "facilitation",
        "Facilitation",
        "Getting more than the loudest two voices into the room.",
        ("practices/04-",),
        (
            Prompt("One or two loud voices dominate our meetings. What would you do?", "Facilitation principles"),
            Prompt("What are your facilitation principles?", "Facilitation principles"),
            Prompt("How do you use Fist of Five in facilitation?", "Facilitation principles"),
            Prompt("How do you facilitate remote sessions?", "Remote specifics"),
        ),
    ),
    Path(
        "agreements",
        "Working agreements",
        "Rules the team writes, owns and is allowed to change.",
        ("templates/team-working-agreement",),
        (
            Prompt("What goes into a team working agreement?", "How we work"),
            Prompt("How does a team change its working agreement?", "How we change this agreement"),
            Prompt("How do we treat each other in the working agreement?", "How we treat each other"),
        ),
    ),
    Path(
        "535",
        "5-3-5",
        "My cap on how much I talk in a one-to-one.",
        ("frameworks/5-3-5", "templates/5-3-5"),
        (
            Prompt("What is 5-3-5 in one sentence?", "In one sentence"),
            Prompt("Is 5-3-5 the length of the meeting?", "The distinction that matters"),
            Prompt("How is 5-3-5 different from Scrum's 3-5-3?", "Why the numbers"),
            Prompt("How do you run a one-to-one?", "5-3-5 One-to-One Guide"),
        ),
    ),
    Path(
        "delivery",
        "Delivery & trust",
        "Planning, flow, value, blockers and earning a team's trust.",
        ("practices/", "templates/", "frameworks/"),  # everything not claimed above
        (
            Prompt("How do you run sprint planning?", "Sprint Planning >"),
            Prompt("How do you run a sprint review?", "Sprint Reviews >"),
            Prompt("What is your escalation path?", "Escalation path"),
            Prompt("How do you deliver bad news to stakeholders?", "Bad news rules"),
            Prompt("How do you build trust with a new team?", "My first 30 days"),
            Prompt("What do you do when work gets stuck?", "When work gets stuck"),
            Prompt("How do you know the work made a difference?", "Measuring Value >"),
            Prompt("What do you do about a blocker the team can't fix?", "Blockers, Dependencies and Change >"),
        ),
    ),
)

# Deliberately NOT covered by the playbook, and labelled that way in the UI.
EDGE_QUESTION = "How do you negotiate salaries for new hires?"

PATHS_BY_KEY = {p.key: p for p in PATHS}


def path_for(source_path: str) -> Path:
    for path in PATHS:  # "delivery" is last, so specific topics win
        if source_path.startswith(path.sources):
            return path
    return PATHS_BY_KEY["delivery"]


def follow_ups(source_paths: list[str], asked: set[str], covered: bool = True) -> list[str]:
    """Up to three unasked questions: two near what was just discussed and one
    from a neighbouring topic. After a "not covered" answer, three different
    topics instead, so nothing implies there's more on the missing one."""
    def fresh(path: Path) -> list[str]:
        return [p.question for p in path.prompts if p.question not in asked]

    if not covered or not source_paths:
        return [qs[0] for qs in map(fresh, PATHS) if qs][:3]

    here = path_for(source_paths[0])
    picks = fresh(here)[:2]
    start = PATHS.index(here)
    for path in PATHS[start + 1 :] + PATHS[:start]:
        for q in fresh(path):
            if len(picks) < 3 and q not in picks:
                picks.append(q)
                break
        if len(picks) >= 3:
            break
    return picks
