import unittest

from rag.retriever import RetrievedChunk
from ui.answers import is_not_covered, section_markdown, split_citations, visible_so_far

RULES = RetrievedChunk("r#1", "practices/06-retrospectives.md", "Retrospectives", "My retro rules", "## My retro rules", 0.3)
SAFE = RetrievedChunk("r#2", "practices/06-retrospectives.md", "Retrospectives", "Blameless learning", "x", 0.2)
CHUNKS = [RULES, SAFE]


class TestCitations(unittest.TestCase):
    def test_trailing_source_list_is_lifted_out(self):
        body, cited, unmatched = split_citations(
            "Sai caps it at two.\n\nSources:\n- Retrospectives > My retro rules", CHUNKS
        )
        self.assertEqual(body, "Sai caps it at two.")
        self.assertEqual(cited, [RULES])
        self.assertFalse(unmatched)

    def test_older_header_bold_and_file_path_are_understood(self):
        text = "A.\n\n**Sections drawn on:**\n* Retrospectives > Blameless learning (practices/06-retrospectives.md)"
        self.assertEqual(split_citations(text, CHUNKS)[1], [SAFE])

    def test_unknown_citation_keeps_the_text_and_is_flagged(self):
        text = "A.\n\nSources:\n- Retrospectives > My retro rules\n- Scrum Guide > Invented"
        body, cited, unmatched = split_citations(text, CHUNKS)
        self.assertEqual(body, text)
        self.assertEqual(cited, [RULES])
        self.assertTrue(unmatched)

    def test_answer_without_a_source_list_is_untouched(self):
        self.assertEqual(split_citations("Just this.", CHUNKS), ("Just this.", [], False))


class TestNotCovered(unittest.TestCase):
    def test_detects_the_refusal_sentence(self):
        for text in ("The playbook doesn't cover that.", "**The playbook doesn’t cover that** at all."):
            self.assertTrue(is_not_covered(text))

    def test_partial_answer_is_not_a_refusal(self):
        self.assertFalse(is_not_covered("Sai does X. The sections I pulled up don't say more."))


class TestStreaming(unittest.TestCase):
    ANSWER = "I cap it at two.\n\nSources of delay come up too.\n\nSources:\n- Retrospectives > My retro rules"

    def test_the_source_list_never_shows_while_an_answer_arrives(self):
        for n in range(1, len(self.ANSWER) + 1):
            shown = visible_so_far(self.ANSWER[:n])
            self.assertNotIn("Sources:", shown)
            self.assertNotIn("My retro rules", shown)
            self.assertTrue(self.ANSWER.startswith(shown))

    def test_what_is_shown_only_grows_and_ends_as_the_final_text(self):
        steps = [visible_so_far(self.ANSWER[:n]) for n in range(1, len(self.ANSWER) + 1)]
        self.assertTrue(all(len(a.rstrip()) <= len(b) for a, b in zip(steps, steps[1:])))
        self.assertEqual(steps[-1], split_citations(self.ANSWER, CHUNKS)[0])


class TestFormatting(unittest.TestCase):
    def test_section_markdown_demotes_headings_and_fixes_links(self):
        chunk = RetrievedChunk(
            "x", "practices/07-conflict-resolution.md", "Conflict", "My process",
            "## My process\n```mermaid\nA-->B\n```\n[prep](../templates/prep.md) [web](https://e.com)", 0.1,
        )
        out = section_markdown(chunk, "https://gh/repo")
        self.assertIn("**My process**", out)
        self.assertNotIn("mermaid", out)
        self.assertIn("(https://gh/repo/blob/main/templates/prep.md)", out)
        self.assertIn("(https://e.com)", out)


if __name__ == "__main__":
    unittest.main()
