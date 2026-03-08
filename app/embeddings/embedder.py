"""
app/embeddings/embedder.py
--------------------------
Thin wrapper around sentence-transformers for consistent encode() interface.

Model choice — all-MiniLM-L6-v2:
- 384-dim output: small enough for FAISS flat index, rich enough for GMM
- Trained on 1B+ sentence pairs; strong cosine-similarity alignment
- ~5x faster than all-mpnet-base-v2 with ~3% lower accuracy on STS benchmarks
  — an acceptable trade-off for a news-retrieval task running on CPU

The embedder is a singleton (module-level instance) so the model is loaded
once and reused across the API request lifecycle.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from app.core.config import settings


class Embedder:
    def __init__(self, model_name: str = settings.EMBEDDING_MODEL) -> None:
        print(f"Loading embedding model: {model_name}")
        self._model = SentenceTransformer(model_name)

    def encode(
        self,
        texts: list[str] | str,
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2 norm → cosine sim == dot product
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


# Module-level singleton — loaded once on first import
_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
