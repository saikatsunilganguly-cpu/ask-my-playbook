import tempfile
import unittest
from pathlib import Path

from rag.chunking import chunk_markdown_file, chunk_repo


SAMPLE_MULTI_SECTION = """# Sample Doc

Intro paragraph that belongs to no section.

## First Section

Some content under the first section.

## Second Section

Some content under the second section.
With a second line.
"""

SAMPLE_NO_H2 = """# Single Section Doc

Just one block of content, no H2 headings at all.
"""


class TestChunkMarkdownFile(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write(self, rel_path: str, content: str) -> Path:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_splits_on_h2_and_keeps_intro_with_first_section(self):
        path = self._write("doc.md", SAMPLE_MULTI_SECTION)
        chunks = chunk_markdown_file(path, self.root)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].doc_title, "Sample Doc")
        self.assertEqual(chunks[0].section_heading, "First Section")
        self.assertIn("Intro paragraph", chunks[0].text)
        self.assertIn("first section", chunks[0].text)
        self.assertEqual(chunks[1].section_heading, "Second Section")
        self.assertIn("second line", chunks[1].text)

    def test_chunk_ids_and_source_path(self):
        path = self._write("templates/sample.md", SAMPLE_MULTI_SECTION)
        chunks = chunk_markdown_file(path, self.root)
        self.assertEqual(chunks[0].chunk_id, "templates/sample.md#0")
        self.assertEqual(chunks[0].source_path, "templates/sample.md")

    def test_file_with_no_h2_becomes_single_chunk(self):
        path = self._write("short.md", SAMPLE_NO_H2)
        chunks = chunk_markdown_file(path, self.root)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].section_heading, "Single Section Doc")

    def test_empty_file_produces_no_chunks(self):
        path = self._write("empty.md", "")
        chunks = chunk_markdown_file(path, self.root)
        self.assertEqual(chunks, [])

    def test_chunk_repo_excludes_readme_by_default(self):
        self._write("README.md", SAMPLE_MULTI_SECTION)
        self._write("practices/one.md", SAMPLE_MULTI_SECTION)
        chunks = chunk_repo(self.root)
        self.assertTrue(all(c.source_path != "README.md" for c in chunks))
        self.assertTrue(any(c.source_path == "practices/one.md" for c in chunks))

    def test_chunk_repo_is_sorted_and_deterministic(self):
        self._write("b_doc.md", SAMPLE_NO_H2)
        self._write("a_doc.md", SAMPLE_NO_H2)
        chunks = chunk_repo(self.root)
        self.assertEqual([c.source_path for c in chunks], ["a_doc.md", "b_doc.md"])


class TestTailSectionMerging(unittest.TestCase):
    def test_repeated_closing_sections_merge_into_one_chunk(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "guide.md"
            f.write_text(
                "# Guide\n\n## Main\n\nReal content.\n\n## What I watch out for\n\nBlame.\n\n"
                "## How I know it's working\n\nHonesty.\n\n## Foundation\n\nScrum Guide.\n",
                encoding="utf-8",
            )
            chunks = chunk_markdown_file(f, root)
        self.assertEqual([c.section_heading for c in chunks],
                         ["Main", "Watch-outs, success signs and foundation"])
        self.assertIn("Blame.", chunks[1].text)
        self.assertIn("Scrum Guide.", chunks[1].text)


if __name__ == "__main__":
    unittest.main()
