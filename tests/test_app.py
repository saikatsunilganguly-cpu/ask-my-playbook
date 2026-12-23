"""Runs the real Streamlit script headlessly with the model call mocked, plus
checks on the architecture the app promises. No network, no API key."""

import json
import os
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from rag.chunking import chunk_repo
from rag.llm import DEFAULT_MODEL, Answer
from rag.prompts import SYSTEM_PROMPT
from rag.retriever import DEFAULT_TOP_K, Retriever
from ui.journey import EDGE_QUESTION, PATHS
from ui.limits import MAX_PER_VISIT, MAX_QUESTION_CHARS, DailyLimit

ROOT = Path(__file__).resolve().parent.parent
RETRO = "How do you run a retrospective?"


def reply(text):
    return Answer(text=text, model=DEFAULT_MODEL, requested_model=DEFAULT_MODEL, host="example.test")


def grounded(question, chunks):
    return reply(f"Sai starts by checking in.\n\nThen data.\n\nSources:\n- {chunks[0].doc_title} > {chunks[0].section_heading}")


def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)


def text_of(at):
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])


class TestArchitectureInvariants(unittest.TestCase):
    def test_index_is_the_97_section_chunking_of_the_vendored_playbook(self):
        lines = (ROOT / "index" / "metadata.jsonl").read_text().splitlines()
        indexed = [json.loads(line) for line in lines]
        fresh = [c.as_dict() for c in chunk_repo(ROOT / "data" / "playbook-src")]
        self.assertEqual(len(indexed), 97)
        self.assertEqual(indexed, fresh)

    def test_local_tfidf_and_the_same_model(self):
        self.assertEqual(Retriever().backend, "tfidf")
        self.assertEqual(DEFAULT_MODEL, "zai-org/GLM-5.4")

    def test_prompt_keeps_the_grounding_contract(self):
        for needed in ("ONLY", "The playbook doesn't cover that.", "first person", "say you are not", "Sources:"):
            self.assertIn(needed, SYSTEM_PROMPT)


class TestApp(unittest.TestCase):
    def test_welcome_screen_makes_no_model_call(self):
        with patch("rag.llm.answer_with_meta") as call:
            at = app().run()
        self.assertFalse(at.exception)
        call.assert_not_called()
        labels = [b.label for b in at.button]
        self.assertIn(PATHS[0].prompts[0].question, labels)
        self.assertIn(EDGE_QUESTION, labels)
        self.assertEqual(at.toggle(key="motion").label, "Animations")

    def test_one_question_means_one_call_with_the_whole_playbook(self):
        with patch("rag.llm.answer_with_meta", side_effect=grounded) as call:
            at = app().run()
            at.chat_input[0].set_value(RETRO).run()
            at.run()
            at.toggle(key="motion").set_value(False).run()
        self.assertFalse(at.exception)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(len(call.call_args.args[1]), len(Retriever().metadata))
        turn = at.session_state["history"][-1]
        self.assertEqual(turn["status"], "ok")
        self.assertEqual(len(turn["cited"]), 1)
        self.assertNotIn("Sources:", turn["content"])
        self.assertIn(turn["cited"][0].section_heading, at.expander[0].label)
        self.assertIn("animation:none !important", text_of(at))

    def test_follow_up_click_goes_through_the_same_pipeline(self):
        with patch("rag.llm.answer_with_meta", side_effect=grounded) as call:
            at = app().run()
            at.button(key="ex_retros_0").click().run()
            follow = next(b for b in at.button if b.key.startswith("next_"))
            label = follow.label
            follow.click().run()
        self.assertEqual(call.call_count, 2)
        self.assertEqual(call.call_args.args[0], label)
        self.assertEqual(len(at.session_state["history"]), 4)

    def test_refusal_is_labelled_and_not_dressed_up_as_cited(self):
        with patch("rag.llm.answer_with_meta", return_value=reply("The playbook doesn't cover that.")):
            at = app().run()
            at.button(key="edge").click().run()
        self.assertEqual(at.session_state["history"][-1]["status"], "not_covered")
        self.assertIn("Not in the playbook", text_of(at))
        self.assertNotIn("Where this came from", text_of(at))

    def test_api_failure_offers_a_manual_retry_only(self):
        with patch("rag.llm.answer_with_meta", side_effect=RuntimeError("boom")) as call:
            at = app().run()
            at.chat_input[0].set_value(RETRO).run()
            at.run()
            self.assertEqual(call.call_count, 1)
            self.assertNotIn("boom", text_of(at))
            at.button(key="retry").click().run()
        self.assertEqual(call.call_count, 2)
        self.assertEqual(len(at.session_state["history"]), 2)

    def test_cited_sections_only_no_list_of_everything_sent(self):
        with patch("rag.llm.answer_with_meta", side_effect=grounded):
            at = app().run()
            at.chat_input[0].set_value(RETRO).run()
        self.assertEqual(len(at.expander), 1)

    def test_visit_limit_stops_calls_and_still_shows_sections(self):
        with patch("rag.llm.answer_with_meta", side_effect=grounded) as call:
            at = app().run()
            at.session_state["asked_count"] = MAX_PER_VISIT
            at.chat_input[0].set_value(RETRO).run()
        self.assertFalse(at.exception)
        call.assert_not_called()
        self.assertEqual(at.session_state["history"][-1]["status"], "limited")
        self.assertEqual(len(at.session_state["history"][-1]["sources"]), DEFAULT_TOP_K)
        self.assertNotIn("Keep exploring", text_of(at))

    def test_start_over_does_not_reset_the_visit_limit(self):
        with patch("rag.llm.answer_with_meta", side_effect=grounded):
            at = app().run()
            at.chat_input[0].set_value(RETRO).run()
            at.button(key="reset").click().run()
        self.assertEqual(at.session_state["asked_count"], 1)

    def test_privacy_note_and_question_length_cap(self):
        at = app().run()
        self.assertIn("leave out names and confidential details", text_of(at))
        self.assertEqual(at.chat_input[0].max_chars, MAX_QUESTION_CHARS)

    def test_safety_answer_does_not_offer_more_topics(self):
        cite = "Get help now.\n\nSources:\n- When It's Bigger Than Scrum > If someone may be in danger"
        with patch("rag.llm.answer_with_meta", return_value=reply(cite)):
            at = app().run()
            at.chat_input[0].set_value("help").run()
        self.assertEqual(len(at.session_state["history"][-1]["cited"]), 1)
        self.assertNotIn("Keep exploring", text_of(at))

    def test_missing_key_never_shows_setup_instructions(self):
        with patch.dict("os.environ"):
            os.environ.pop("NEBIUS_API_KEY", None)
            at = app().run()
            at.chat_input[0].set_value(RETRO).run()
        self.assertFalse(at.exception)
        self.assertIn("closest parts of my playbook", text_of(at))
        self.assertNotIn("API_KEY", text_of(at))
        self.assertEqual(len(at.expander), 1)

    def test_start_over_clears_the_conversation(self):
        with patch("rag.llm.answer_with_meta", side_effect=grounded):
            at = app().run()
            at.chat_input[0].set_value(RETRO).run()
            at.button(key="reset").click().run()
        self.assertEqual(at.session_state["history"], [])


class TestDailyLimit(unittest.TestCase):
    def test_allows_up_to_the_limit_then_stops(self):
        daily = DailyLimit(2)
        self.assertEqual([daily.take() for _ in range(3)], [True, True, False])


class TestAccessibility(unittest.TestCase):
    def test_reduced_motion_is_respected_and_nothing_loops(self):
        css = (ROOT / "app.py").read_text()
        self.assertIn("prefers-reduced-motion: reduce", css)
        self.assertIsNone(re.search(r"animation:[^;]*infinite", css))


if __name__ == "__main__":
    unittest.main()
