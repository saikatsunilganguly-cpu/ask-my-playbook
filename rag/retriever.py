"""Loads the prebuilt index and answers similarity queries with plain numpy
(the corpus is ~70 short chunks, nowhere near the size that needs FAISS)."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import chunk_embedding_text, embed_query, refit_tfidf_in_memory

DEFAULT_TOP_K = 8  # closest sections by wording, shown when there is no cited answer
DEFAULT_INDEX_DIR = Path(__file__).resolve().parent.parent / "index"


@dataclass
class RetrievedChunk:
    chunk_id: str
    source_path: str
    doc_title: str
    section_heading: str
    text: str
    score: float


class Retriever:
    def __init__(self, index_dir: Path = DEFAULT_INDEX_DIR):
        self.index_dir = index_dir
        vectors_path = index_dir / "vectors.npy"
        metadata_path = index_dir / "metadata.jsonl"
        manifest_path = index_dir / "manifest.json"
        if not vectors_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"No prebuilt index found in {index_dir}. Run "
                "`python scripts/build_index.py` first."
            )
        self.vectors: np.ndarray = np.load(vectors_path)
        self.metadata: list[dict] = [
            json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()
        ]
        self.manifest: dict = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        )
        self.backend: str = self.manifest.get("embedding_backend", "tfidf")
        if len(self.metadata) != self.vectors.shape[0]:
            raise ValueError("Index vectors and metadata are out of sync — rebuild the index.")
        self._check_sklearn_version()

    def _check_sklearn_version(self) -> None:
        """Warn loudly (not just scikit-learn's own buried warning) when the
        installed sklearn differs from the one that built this index. A
        version mismatch here doesn't reliably raise an error — it can
        silently unpickle into a broken transformer that returns the same
        near-zero score for every query, which looks like "it ran fine" but
        isn't. Rebuilding with scripts/build_index.py fixes it in one step.
        """
        if self.backend != "tfidf":
            return
        built_with = self.manifest.get("sklearn_version")
        if not built_with:
            return
        import sklearn

        if sklearn.__version__ != built_with:
            # Self-heal: refit in memory (milliseconds for ~60 chunks) so the
            # query transform and the vectors always come from the same
            # scikit-learn, instead of trusting a stale pickle.
            self.vectors = refit_tfidf_in_memory(
                [chunk_embedding_text(m) for m in self.metadata], self.index_dir
            )
            warnings.warn(
                f"\n\nThis index was built with scikit-learn {built_with}, but "
                f"{sklearn.__version__} is installed. The pickled TF-IDF "
                "vectorizer can silently produce meaningless (near-identical, "
                "near-zero) similarity scores across a version mismatch rather "
                "than raising an error. The index was refit in memory to stay "
                "correct; make that permanent with:\n\n"
                "    python scripts/build_index.py\n",
                RuntimeWarning,
                stacklevel=2,
            )

    def all_sections(self) -> list[RetrievedChunk]:
        """The whole playbook in reading order. It is small enough to send to
        the model complete, so a word-match miss can't hide a section."""
        return [
            RetrievedChunk(**{k: m[k] for k in (
                "chunk_id", "source_path", "doc_title", "section_heading", "text"
            )}, score=0.0)
            for m in self.metadata
        ]

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        q = embed_query(query, self.index_dir, backend=self.backend)
        scores = self.vectors @ q  # cosine similarity: both sides are unit-normalized
        top_idx = np.argsort(-scores)[:top_k]
        results = []
        for i in top_idx:
            m = self.metadata[i]
            results.append(
                RetrievedChunk(
                    chunk_id=m["chunk_id"],
                    source_path=m["source_path"],
                    doc_title=m["doc_title"],
                    section_heading=m["section_heading"],
                    text=m["text"],
                    score=float(scores[i]),
                )
            )
        return results
