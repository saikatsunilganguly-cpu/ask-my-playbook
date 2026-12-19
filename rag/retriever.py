"""Loads the prebuilt index and answers similarity queries with plain numpy
(the corpus is ~70 short chunks, nowhere near the size that needs FAISS)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import embed_query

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

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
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
