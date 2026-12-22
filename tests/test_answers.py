import unittest

from rag.retriever import RetrievedChunk
from ui.answers import is_not_covered, section_markdown, split_citations, to_blocks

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


class TestFormatting(unittest.TestCase):
    def test_paragraphs_split_but_lists_and_code_stay_whole(self):
        body = "Intro.\n\n1. One\n\n2. Two\n\n```\na\n\nb\n```\n\nEnd."
        self.assertEqual(to_blocks(body), ["Intro.", "1. One\n\n2. Two", "```\na\n\nb\n```", "End."])

    def test_no_words_are_lost(self):
        body = "One two.\n\n- three\n- four\n\nfive"
        self.assertEqual("\n\n".join(to_blocks(body)).split(), body.split())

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
