"""Embedding backend for retrieval, pluggable via the EMBEDDING_BACKEND env var.

Retrieval is the part of a RAG app that gets re-run on every rebuild and every
query, so it stays free and local rather than calling a paid API. Two
backends are supported:

  "tfidf"  (default) — scikit-learn character n-gram TF-IDF. Pure PyPI,
            no model download, fully deterministic. Good enough for a ~70
            chunk, single-domain corpus like this playbook, and guaranteed
            to build in any environment, offline included.

  "minilm" — sentence-transformers/all-MiniLM-L6-v2. Real sentence
            embeddings, noticeably better semantic matching on paraphrased
            questions, but needs a one-time download from huggingface.co on
            first run. Use this on a machine with normal internet access:

                EMBEDDING_BACKEND=minilm python scripts/build_index.py

Nebius credits are spent only on the generation step (rag/llm.py), where the
model actually has to reason over the retrieved text — not on embeddings.
"""

from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

BACKEND = os.environ.get("EMBEDDING_BACKEND", "tfidf").lower()
MINILM_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype("float32")


# --------------------------------------------------------------------------
# tfidf backend
# --------------------------------------------------------------------------


def _tfidf_vectorizer_path(index_dir: Path) -> Path:
    return index_dir / "tfidf_vectorizer.pkl"


def chunk_embedding_text(m: dict) -> str:
    """What gets embedded for a chunk: title + heading + body. The heading words
    ("retro rules", "escalation path") are the strongest signal a question
    shares with a section, so they must be part of the indexed text."""
    return f"{m.get('doc_title', '')} > {m.get('section_heading', '')}\n{m['text']}"


def _new_pipeline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline

    # Character n-grams (not whole words) so "retrospective" matches "retro",
    # "escalates" matches "escalation", "one-to-one" matches "1:1 guide". On the
    # 16-question check in tests/test_retrieval_quality.py this recalls 0.88 of
    # the sections a question needs, vs 0.46 for the earlier word-level TF-IDF+SVD.
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    )


_PIPELINES: dict[Path, object] = {}


def fit_tfidf(texts: list[str], index_dir: Path) -> np.ndarray:
    """Fit TF-IDF on the corpus, save the fitted transform, return vectors."""
    pipeline = _new_pipeline()
    vectors = pipeline.fit_transform(texts).toarray()

    index_dir.mkdir(exist_ok=True)
    with _tfidf_vectorizer_path(index_dir).open("wb") as f:
        pickle.dump(pipeline, f)
    _PIPELINES[index_dir] = pipeline

    return _l2_normalize(np.asarray(vectors))


def refit_tfidf_in_memory(texts: list[str], index_dir: Path) -> np.ndarray:
    """Self-heal for a scikit-learn version mismatch: the corpus is ~60 short
    chunks, so refitting takes milliseconds and never touches the pickle on disk."""
    pipeline = _new_pipeline()
    vectors = pipeline.fit_transform(texts).toarray()
    _PIPELINES[index_dir] = pipeline
    return _l2_normalize(np.asarray(vectors))


def _load_tfidf_pipeline(index_dir: Path):
    if index_dir not in _PIPELINES:
        with _tfidf_vectorizer_path(index_dir).open("rb") as f:
            _PIPELINES[index_dir] = pickle.load(f)
    return _PIPELINES[index_dir]


def embed_query_tfidf(text: str, index_dir: Path) -> np.ndarray:
    pipeline = _load_tfidf_pipeline(index_dir)
    vector = pipeline.transform([text]).toarray()
    return _l2_normalize(np.asarray(vector))[0]


# --------------------------------------------------------------------------
# minilm backend (optional, needs internet access to huggingface.co once)
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _minilm_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MINILM_MODEL_NAME)


def embed_texts_minilm(texts: list[str]) -> np.ndarray:
    vectors = _minilm_model().encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.astype("float32")


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------


def fit_and_embed(texts: list[str], index_dir: Path, backend: str = BACKEND) -> np.ndarray:
    """Used only at index-build time (fits the tfidf transform if needed)."""
    if backend == "minilm":
        return embed_texts_minilm(texts)
    if backend == "tfidf":
        return fit_tfidf(texts, index_dir)
    raise ValueError(f"Unknown EMBEDDING_BACKEND: {backend!r}")


def embed_query(text: str, index_dir: Path, backend: str = BACKEND) -> np.ndarray:
    """Used at query time — must match whatever backend built the index."""
    if backend == "minilm":
        return embed_texts_minilm([text])[0]
    if backend == "tfidf":
        return embed_query_tfidf(text, index_dir)
    raise ValueError(f"Unknown EMBEDDING_BACKEND: {backend!r}")
