import os
from pydantic_settings import BaseSettings
from pathlib import Path

# ── Paths
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FAISS_DIR = ROOT_DIR / "faiss_index"
MODELS_DIR = ROOT_DIR / "models"
LOCAL_MODEL_DIR = MODELS_DIR / "nomic-embed-text-v1.5"

NEWSGROUPS_DIR = RAW_DIR / "20_newsgroups"

# Configure HuggingFace offline mode if offline mode is active
OFFLINE_MODE_ENV = os.getenv("OFFLINE_MODE", "true").lower() in ("true", "1", "yes")
if OFFLINE_MODE_ENV:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


class Settings(BaseSettings):
    # ── Offline & Network Configuration
    OFFLINE_MODE: bool = OFFLINE_MODE_ENV
    LOCAL_MODEL_PATH: str = str(LOCAL_MODEL_DIR)

    # ── Data Preprocessing
    MIN_DOC_LENGTH: int = 50  # characters; shorter posts are noise
    MAX_DOC_LENGTH: int = 2000  # truncate runaway posts
    PROCESSED_DOCS_PATH: str = str(PROCESSED_DIR / "documents.pkl")

    # ── Embedding (Matryoshka Representation Learning)
    # nomic-ai/nomic-embed-text-v1.5: 768-dim, 8192 context, native Matryoshka slicing down to 64D
    EMBEDDING_MODEL: str = str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else "nomic-ai/nomic-embed-text-v1.5"
    EMBEDDING_DIM: int = 768
    MRL_DIM: int = 64  # Native Matryoshka subvector dimension for clustering (replaces PCA)
    DOC_PREFIX: str = "search_document: "
    QUERY_PREFIX: str = "search_query: "
    EMBEDDING_MAX_SEQ_LENGTH: int = 512  # Capped from 8192 to prevent quadratic OOM on consumer GPUs
    EMBEDDING_BATCH_SIZE: int = 32  # GPU batch size

    # ── Vector Store
    FAISS_INDEX_PATH: str = str(FAISS_DIR / "index.faiss")
    FAISS_DOCSTORE_PATH: str = str(FAISS_DIR / "docstore.pkl")

    # ── Clustering
    N_CLUSTERS: int = 35
    CLUSTER_COVARIANCE_TYPE: str = "diag"
    CLUSTER_MAX_ITER: int = 200
    CLUSTER_RANDOM_STATE: int = 42
    CLUSTER_MODEL_PATH: str = str(PROCESSED_DIR / "gmm_model.pkl")
    CLUSTER_ASSIGNMENTS_PATH: str = str(PROCESSED_DIR / "cluster_assignments.pkl")

    # ── Semantic Cache
    # Cosine similarity threshold: queries with similarity >= this are cache hits.
    CACHE_SIMILARITY_THRESHOLD: float = 0.70

    # ── API
    APP_TITLE: str = "Semantic Search API"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False

    class Config:
        env_file = ".env"


settings = Settings()
