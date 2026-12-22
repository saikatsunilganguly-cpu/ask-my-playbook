#!/usr/bin/env python3
"""Builds the prebuilt retrieval index committed under /index.

Run this whenever data/playbook-src changes (i.e. whenever the real
Scrum-Master-Playbook repo gets new content and you re-sync it here):

    python scripts/build_index.py                       # tfidf backend (default, offline)
    EMBEDDING_BACKEND=minilm python scripts/build_index.py   # real sentence embeddings
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.chunking import chunk_repo  # noqa: E402
from rag.embeddings import chunk_embedding_text, fit_and_embed  # noqa: E402

PLAYBOOK_SRC = ROOT / "data" / "playbook-src"
INDEX_DIR = ROOT / "index"


def main() -> None:
    backend = os.environ.get("EMBEDDING_BACKEND", "tfidf").lower()

    chunks = chunk_repo(PLAYBOOK_SRC)
    if not chunks:
        raise SystemExit(f"No markdown found under {PLAYBOOK_SRC}")

    print(f"Chunked {PLAYBOOK_SRC} into {len(chunks)} sections.")
    print(f"Embedding backend: {backend}")
    texts = [chunk_embedding_text(c.as_dict()) for c in chunks]
    vectors = fit_and_embed(texts, INDEX_DIR, backend=backend)

    INDEX_DIR.mkdir(exist_ok=True)
    import numpy as np

    np.save(INDEX_DIR / "vectors.npy", vectors)

    with (INDEX_DIR / "metadata.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.as_dict(), ensure_ascii=False) + "\n")

    manifest = {
        "embedding_backend": backend,
        "num_chunks": vectors.shape[0],
        "dims": int(vectors.shape[1]),
        "source": str(PLAYBOOK_SRC.relative_to(ROOT)),
    }
    if backend == "tfidf":
        import sklearn

        # The tfidf backend pickles a fitted scikit-learn Pipeline
        # (index/tfidf_vectorizer.pkl). Unpickling that file with a
        # different scikit-learn version than built it doesn't always
        # error — it can silently return wrong/zero vectors instead, which
        # is worse. Recording the build-time version lets the retriever
        # detect a mismatch and tell you to rebuild, rather than you
        # noticing only because every search returns the same nonsense.
        manifest["sklearn_version"] = sklearn.__version__
    (INDEX_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Wrote {vectors.shape[0]} vectors (dim={vectors.shape[1]}) to {INDEX_DIR}/")


if __name__ == "__main__":
    main()
