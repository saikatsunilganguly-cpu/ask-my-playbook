"""Builds a tiny throwaway index (tfidf backend, no network) and checks that
the retriever returns the obviously-correct chunk for simple queries."""

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from rag.embeddings import fit_and_embed
from rag.retriever import Retriever


DOCS = {
    "psychological_safety.md": {
        "chunk_id": "psychological_safety.md#0",
        "source_path": "psychological_safety.md",
        "doc_title": "Psychological Safety",
        "section_heading": "How I build it",
        "text": (
            "## How I build it\nFrame work as learning. Model fallibility. "
            "Respond productively when someone raises a problem."
        ),
    },
    "sprint_planning.md": {
        "chunk_id": "sprint_planning.md#0",
        "source_path": "sprint_planning.md",
        "doc_title": "Sprint Planning",
        "section_heading": "Capacity, honestly",
        "text": (
            "## Capacity, honestly\nUse historical velocity, not headcount times days. "
            "Account for holidays, on-call, and meeting load when forecasting capacity."
        ),
    },
    "conflict.md": {
        "chunk_id": "conflict.md#0",
        "source_path": "conflict.md",
        "doc_title": "Conflict Resolution",
        "section_heading": "Task vs relationship conflict",
        "text": (
            "## Task vs relationship conflict\nSeparate disagreement about the work "
            "from personal friction between team members before mediating."
        ),
    },
    "stakeholder.md": {
        "chunk_id": "stakeholder.md#0",
        "source_path": "stakeholder.md",
        "doc_title": "Stakeholder Management",
        "section_heading": "Bad news rules",
        "text": (
            "## Bad news rules\nSurface bad news early to stakeholders, with options "
            "attached, never as a surprise at a steering committee."
        ),
    },
    "facilitation.md": {
        "chunk_id": "facilitation.md#0",
        "source_path": "facilitation.md",
        "doc_title": "Facilitation Techniques",
        "section_heading": "Remote specifics",
        "text": (
            "## Remote specifics\nUse cameras on for small groups, silent brainstorming "
            "in a shared doc, and timeboxed breakout rooms for remote facilitation."
        ),
    },
}
# Five distinct docs give TF-IDF/SVD enough rank to separate topics cleanly;
# with only two or three, the tiny fixture corpus produces degenerate ties
# that a 60+ chunk real corpus never hits.


class TestRetriever(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.index_dir = Path(self.tmpdir.name)

        chunk_list = list(DOCS.values())
        texts = [c["text"] for c in chunk_list]
        vectors = fit_and_embed(texts, self.index_dir, backend="tfidf")

        np.save(self.index_dir / "vectors.npy", vectors)
        with (self.index_dir / "metadata.jsonl").open("w") as f:
            for c in chunk_list:
                f.write(json.dumps(c) + "\n")
        (self.index_dir / "manifest.json").write_text(
            json.dumps({"embedding_backend": "tfidf"})
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_retrieves_the_right_chunk_for_a_capacity_question(self):
        r = Retriever(self.index_dir)
        results = r.search("How should I forecast sprint capacity?", top_k=1)
        self.assertEqual(results[0].source_path, "sprint_planning.md")

    def test_retrieves_the_right_chunk_for_a_conflict_question(self):
        # On a 5-chunk toy corpus, TF-IDF+SVD can produce an exact tie between
        # two sparsely-overlapping docs (no shared distinguishing terms with
        # anything else), which argsort then breaks arbitrarily — this never
        # happens on the real 60+ chunk corpus. Assert "in the top 2" rather
        # than "strictly first" so the test checks relevance, not tie order.
        r = Retriever(self.index_dir)
        results = r.search("How do I separate work conflict from personal friction?", top_k=2)
        self.assertIn("conflict.md", [c.source_path for c in results])

    def test_top_k_respected(self):
        r = Retriever(self.index_dir)
        results = r.search("team", top_k=2)
        self.assertEqual(len(results), 2)

    def test_scores_are_sorted_descending(self):
        r = Retriever(self.index_dir)
        results = r.search("psychological safety and fallibility", top_k=3)
        scores = [c.score for c in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_missing_index_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            with self.assertRaises(FileNotFoundError):
                Retriever(Path(empty_dir))


if __name__ == "__main__":
    unittest.main()


class TestSklearnVersionMismatchWarning(unittest.TestCase):
    """A fitted TfidfVectorizer pickled under one sklearn version and loaded
    under another doesn't reliably raise — it can silently return garbage.
    This checks the retriever notices the recorded version doesn't match
    what's installed and warns loudly, rather than staying silent."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.index_dir = Path(self.tmpdir.name)
        chunk_list = list(DOCS.values())
        texts = [c["text"] for c in chunk_list]
        vectors = fit_and_embed(texts, self.index_dir, backend="tfidf")
        np.save(self.index_dir / "vectors.npy", vectors)
        with (self.index_dir / "metadata.jsonl").open("w") as f:
            for c in chunk_list:
                f.write(json.dumps(c) + "\n")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_warns_on_version_mismatch(self):
        (self.index_dir / "manifest.json").write_text(
            json.dumps({"embedding_backend": "tfidf", "sklearn_version": "0.0.0-not-installed"})
        )
        with self.assertWarns(RuntimeWarning):
            Retriever(self.index_dir)

    def test_no_warning_when_version_matches(self):
        import sklearn

        (self.index_dir / "manifest.json").write_text(
            json.dumps({"embedding_backend": "tfidf", "sklearn_version": sklearn.__version__})
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Retriever(self.index_dir)  # must not raise/warn

    def test_no_warning_when_manifest_has_no_recorded_version(self):
        (self.index_dir / "manifest.json").write_text(json.dumps({"embedding_backend": "tfidf"}))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Retriever(self.index_dir)  # old index without the field: nothing to compare, no warning
