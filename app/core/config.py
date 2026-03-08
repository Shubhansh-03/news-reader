from pydantic_settings import BaseSettings
from pathlib import Path

# ── Paths
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FAISS_DIR = ROOT_DIR / "faiss_index"

NEWSGROUPS_DIR = RAW_DIR / "20_newsgroups"


class Settings(BaseSettings):
    # ── Data Preprocessing
    MIN_DOC_LENGTH: int = 50  # characters; shorter posts are noise
    MAX_DOC_LENGTH: int = 2000  # truncate runaway posts
    PROCESSED_DOCS_PATH: str = str(PROCESSED_DIR / "documents.pkl")
     
    # ── Embedding
    # all-MiniLM-L6-v2: fast, 384-dim, strong semantic signal for short texts.
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    # ── Vector Store
    FAISS_INDEX_PATH: str = str(FAISS_DIR / "index.faiss")
    FAISS_DOCSTORE_PATH: str = str(FAISS_DIR / "docstore.pkl")

    # ── Clustering
    N_CLUSTERS: int = 20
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
