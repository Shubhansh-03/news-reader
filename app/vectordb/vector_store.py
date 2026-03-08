from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np

from app.core.config import settings, FAISS_DIR


class VectorStore:
    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP
        self._docstore: list[dict] = []

    # ── Build

    def build(self, embeddings: np.ndarray, documents: list[dict]) -> None:
        assert len(embeddings) == len(documents), (
            "embeddings and documents must be same length"
        )
        assert embeddings.dtype == np.float32, "FAISS requires float32"

        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)  # inner product = cosine for normed vecs
        self._index.add(embeddings)  # type: ignore
        self._docstore = documents
        print(f"FAISS index built: {self._index.ntotal:,} vectors, dim={dim}")

    # ── Persist / Load

    def save(self) -> None:
        FAISS_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, settings.FAISS_INDEX_PATH)
        with open(settings.FAISS_DOCSTORE_PATH, "wb") as f:
            pickle.dump(self._docstore, f)
        print(f"Saved index → {settings.FAISS_INDEX_PATH}")
        print(f"Saved docstore → {settings.FAISS_DOCSTORE_PATH}")

    def load(self) -> None:
        index_path = Path(settings.FAISS_INDEX_PATH)
        store_path = Path(settings.FAISS_DOCSTORE_PATH)

        if not index_path.exists() or not store_path.exists():
            raise FileNotFoundError(
                "FAISS index not found. Run scripts/build_index.py first.\n"
                f"  Expected: {index_path}\n"
                f"  Expected: {store_path}"
            )

        self._index = faiss.read_index(str(index_path))
        with open(store_path, "rb") as f:
            self._docstore = pickle.load(f)
        print(f"Loaded FAISS index: {self._index.ntotal:,} vectors")

    # ── Query

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        if self._index is None:
            raise RuntimeError("Index not loaded. Call load() or build() first.")

        vec = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self._index.search(vec, top_k)  # type: ignore

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc = dict(self._docstore[idx])
            doc["score"] = float(score)
            results.append(doc)

        return results

    @property
    def size(self) -> int:
        return self._index.ntotal if self._index else 0


# ── Module-level singleton

_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
        _store.load()
    return _store
