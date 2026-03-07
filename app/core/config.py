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


    class Config:
        env_file = ".env"

settings = Settings()
