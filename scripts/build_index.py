import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.data_loader import load_and_preprocess
from app.core.config import settings, PROCESSED_DIR, FAISS_DIR
from app.embeddings.embedder import Embedder
from app.vectordb.vector_store import VectorStore

EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings.npy"


def main() -> None:
    print("=" * 60)
    print("Step 1/3 — Loading documents")
    print("=" * 60)
    documents = load_and_preprocess()
    texts = [d["text"] for d in documents]
    print(f"Documents loaded: {len(texts):,}")

    print("\n" + "=" * 60)
    print("Step 2/3 — Embedding documents")
    print("=" * 60)

    embedder = Embedder()
    embeddings = embedder.encode(
        texts,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
        show_progress=True,
    )
    print(f"Embeddings shape: {embeddings.shape}  dtype: {embeddings.dtype}")

    # Save raw embeddings for clustering script
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"Saved embeddings → {EMBEDDINGS_PATH}")

    print("\n" + "=" * 60)
    print("Step 3/3 — Building FAISS index")
    print("=" * 60)

    # Strip internal _path field before storing in docstore
    clean_docs = [{k: v for k, v in doc.items() if k != "_path"} for doc in documents]

    store = VectorStore()
    store.build(embeddings, clean_docs)
    store.save()

    print("\n✓ build_index.py complete")
    print(f"  Documents indexed : {store.size:,}")
    print(f"  Embeddings saved  : {EMBEDDINGS_PATH}")
    print(f"  FAISS index saved : {settings.FAISS_INDEX_PATH}")


if __name__ == "__main__":
    main()
