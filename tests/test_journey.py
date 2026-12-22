"""Every suggested question must reach the section it promises, on the real index."""

import unittest

from rag.retriever import DEFAULT_TOP_K, Retriever
from ui.answers import label_of
from ui.journey import PATHS, follow_ups, path_for


class TestSuggestionsAreBackedByThePlaybook(unittest.TestCase):
    def test_each_prompt_retrieves_its_section(self):
        retriever = Retriever()
        for path in PATHS:
            for prompt in path.prompts:
                labels = [label_of(c) for c in retriever.search(prompt.question, DEFAULT_TOP_K)]
                with self.subTest(question=prompt.question):
                    self.assertTrue(any(prompt.expects in l for l in labels), labels)


class TestFollowUps(unittest.TestCase):
    def test_stays_on_topic_then_offers_a_neighbour(self):
        picks = follow_ups(["practices/06-retrospectives.md"], asked=set())
        topic = [p.question for p in path_for("practices/06-retrospectives.md").prompts]
        self.assertEqual(len(picks), 3)
        self.assertTrue(set(picks[:2]) <= set(topic))
        self.assertNotIn(picks[2], topic)

    def test_never_repeats_an_asked_question(self):
        first = follow_ups(["practices/06-retrospectives.md"], asked=set())
        again = follow_ups(["practices/06-retrospectives.md"], asked=set(first))
        self.assertFalse(set(first) & set(again))

    def test_after_a_refusal_offers_different_topics(self):
        picks = follow_ups(["templates/difficult-conversation-prep.md"], set(), covered=False)
        owners = {p.key for q in picks for p in PATHS if q in [x.question for x in p.prompts]}
        self.assertEqual(len(owners), 3)


if __name__ == "__main__":
    unittest.main()
