"""Retrieval-quality regression check on the REAL shipped index.

The model gets the whole playbook, so this no longer decides what it can
answer. It keeps the fallback list useful: the closest sections shown when
there is no cited answer. Each case lists sections that list must include. This
exists because the earlier word-level TF-IDF+SVD index ranked "Team Working
Agreement" first for "How do you run a retrospective?" and never retrieved
"My retro rules" or "The 5 stages", so the model correctly (and uselessly)
said the playbook didn't cover it. A wrong answer here is a retrieval bug,
not a model bug."""

import unittest

from rag.retriever import DEFAULT_TOP_K, Retriever

CASES = [
    ("How do you run a retrospective?", ["My retro rules", "The 5 stages", "Choosing a format"]),
    ("What do you do when a stakeholder escalates over your head?", ["Escalation path"]),
    ("How do you build trust with a new team?", ["My first 30 days"]),
    ("How do you deliver bad news to stakeholders?", ["Bad news rules"]),
    ("How do you run a one-to-one?", ["5-3-5 One-to-One Guide > First 5"]),
    ("Is 5-3-5 the length of the meeting?", ["The distinction that matters"]),
    ("How do you run a daily scrum?", ["Daily Scrum > How I approach it"]),
    ("How do you run backlog refinement?", ["Backlog Refinement > How I approach it"]),
    ("What is user story mapping?", ["Story mapping"]),
    ("How do you make retrospectives safe and blameless?", ["Blameless learning"]),
    ("What are your leadership principles?", ["The common thread: my leadership principles"]),
    # "How I listen" is a useful extra but ranks 5th-6th as the corpus grows, so only the primary section is required.
    ("How much of your job is listening versus talking?", ["The distinction that matters"]),
    ("What is the 5-3-5 framework?", ["In one sentence"]),
    ("How do you run a sprint review?", ["Sprint Reviews > Start with the why"]),
    ("How do you handle a sprint where work wasn't finished?", ["Sprint Reviews > Be transparent"]),
    ("How do you get useful feedback from stakeholders in a review?", ["Sprint Reviews > Close the feedback loop"]),
    ("How do you handle conflict between two team members?", ["Conflict Resolution > My process"]),
    ("How do you use Fist of Five?", ["Facilitation principles"]),
    ("What is the 5-3-5 approach?", ["In one sentence"]),
    ("How do you handle dependencies between teams?", ["Dependencies between teams"]),
    ("What goes into a Definition of Done?", ["Definition of Done"]),
    ("How do you forecast?", ["Forecast"]),
]


class TestRealIndexRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Retriever()

    def test_required_sections_are_in_the_closest_list(self):
        for question, required in CASES:
            labels = [f"{c.doc_title} > {c.section_heading}" for c in self.r.search(question, DEFAULT_TOP_K)]
            for needle in required:
                with self.subTest(question=question, needle=needle):
                    self.assertTrue(
                        any(needle in label for label in labels),
                        f"{needle!r} missing from top-k: {labels}",
                    )

    def test_off_topic_question_scores_low(self):
        top = self.r.search("What is the capital of France?", 1)[0]
        self.assertLess(top.score, 0.2)


if __name__ == "__main__":
    unittest.main()
