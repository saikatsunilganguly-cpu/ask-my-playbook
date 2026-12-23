"""Checks the prompt-building and the Nebius call shape, with the OpenAI
client mocked out — no network, no key required to run these."""

import os
import unittest
from unittest.mock import MagicMock, patch

from rag.prompts import build_user_prompt
from rag.retriever import RetrievedChunk


class TestPromptBuilding(unittest.TestCase):
    def test_user_prompt_includes_question_and_labelled_excerpts(self):
        excerpts = [
            {
                "doc_title": "Retrospectives",
                "section_heading": "AI-assisted retros",
                "source_path": "practices/06-retrospectives.md",
                "text": "Some retro content.",
            }
        ]
        prompt = build_user_prompt("How do I run an AI-assisted retro?", excerpts)
        self.assertIn("How do I run an AI-assisted retro?", prompt)
        self.assertIn("Retrospectives > AI-assisted retros", prompt)
        self.assertIn("Some retro content.", prompt)


class TestAnswerQuestion(unittest.TestCase):
    def setUp(self):
        os.environ["NEBIUS_API_KEY"] = "test-key"
        self.chunk = RetrievedChunk(
            chunk_id="x#0",
            source_path="practices/x.md",
            doc_title="X",
            section_heading="Y",
            text="Z content.",
            score=0.9,
        )

    def tearDown(self):
        os.environ.pop("NEBIUS_API_KEY", None)

    def test_missing_api_key_raises_before_any_network_call(self):
        os.environ.pop("NEBIUS_API_KEY", None)
        from rag.llm import NebiusNotConfigured, answer_question

        with self.assertRaises(NebiusNotConfigured):
            answer_question("question", [self.chunk])

    def test_calls_nebius_base_url_with_grounded_messages(self):
        from rag import llm

        fake_message = MagicMock(content="Grounded answer.")
        fake_response = MagicMock(choices=[MagicMock(message=fake_message)])

        with patch("openai.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = fake_response
            result = llm.answer_question("question", [self.chunk])

        self.assertEqual(result, "Grounded answer.")
        self.assertEqual(
            MockOpenAI.call_args.kwargs["base_url"],
            "https://api.tokenfactory.eu-south1.nebius.com/v1/",
        )
        messages = MockOpenAI.return_value.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(messages[0]["role"], "system")
        call = MockOpenAI.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(call["max_tokens"], llm.MAX_ANSWER_TOKENS)
        self.assertEqual(MockOpenAI.call_args.kwargs["timeout"], llm.TIMEOUT_SECONDS)
        self.assertIn("ONLY", messages[0]["content"])
        self.assertIn("Z content.", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()


class TestProvenance(unittest.TestCase):
    """The model name shown/logged must be what the API reported, not what we asked for."""

    def setUp(self):
        os.environ["NEBIUS_API_KEY"] = "test-key"
        self.chunk = RetrievedChunk("x#0", "practices/x.md", "X", "Y", "Z content.", 0.9)

    def tearDown(self):
        os.environ.pop("NEBIUS_API_KEY", None)

    def test_default_model_is_glm(self):
        from rag import llm

        self.assertEqual(llm.DEFAULT_MODEL, "zai-org/GLM-5.4")

    def test_reports_served_model_and_host_from_response(self):
        from rag import llm

        resp = MagicMock(choices=[MagicMock(message=MagicMock(content="A."))])
        resp.model = "zai-org/GLM-5.4"
        with patch("openai.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = resp
            ans = llm.answer_with_meta("q", [self.chunk], model="requested/model")
        self.assertEqual(ans.model, "zai-org/GLM-5.4")
        self.assertEqual(ans.requested_model, "requested/model")
        self.assertEqual(ans.host, "api.tokenfactory.eu-south1.nebius.com")

    def test_cut_short_answer_is_flagged(self):
        from rag import llm

        for reason, expected in (("length", True), ("stop", False)):
            choice = MagicMock(message=MagicMock(content="A."), finish_reason=reason)
            with patch("openai.OpenAI") as MockOpenAI:
                MockOpenAI.return_value.chat.completions.create.return_value = MagicMock(choices=[choice])
                self.assertEqual(llm.answer_with_meta("q", [self.chunk]).truncated, expected)

    def test_api_error_propagates_for_the_ui_to_handle(self):
        from rag import llm

        with patch("openai.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.side_effect = RuntimeError("404")
            with self.assertRaises(RuntimeError):
                llm.answer_with_meta("q", [self.chunk])
