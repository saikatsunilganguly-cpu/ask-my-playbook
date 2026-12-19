"""Embedding backend for retrieval, pluggable via the EMBEDDING_BACKEND env var.

Retrieval is the part of a RAG app that gets re-run on every rebuild and every
query, so it stays free and local rather than calling a paid API. Two
backends are supported:

  "tfidf"  (default) — scikit-learn TF-IDF + truncated SVD (LSA). Pure PyPI,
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
SVD_DIMS = 128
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


def fit_tfidf(texts: list[str], index_dir: Path) -> np.ndarray:
    """Fit TF-IDF + SVD on the corpus, save the fitted transform, return vectors."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.pipeline import make_pipeline

    n_components = min(SVD_DIMS, max(2, len(texts) - 1))
    pipeline = make_pipeline(
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,  # log-scale term frequency so one repeated
            # keyword in a long table-of-contents-like chunk doesn't
            # outweigh a tightly on-topic short section
        ),
        TruncatedSVD(n_components=n_components, random_state=42),
    )
    vectors = pipeline.fit_transform(texts)

    index_dir.mkdir(exist_ok=True)
    with _tfidf_vectorizer_path(index_dir).open("wb") as f:
        pickle.dump(pipeline, f)

    return _l2_normalize(np.asarray(vectors))


@lru_cache(maxsize=1)
def _load_tfidf_pipeline(index_dir: Path):
    with _tfidf_vectorizer_path(index_dir).open("rb") as f:
        return pickle.load(f)


def embed_query_tfidf(text: str, index_dir: Path) -> np.ndarray:
    pipeline = _load_tfidf_pipeline(index_dir)
    vector = pipeline.transform([text])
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
