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
        self.assertIn("ONLY", messages[0]["content"])
        self.assertIn("Z content.", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
