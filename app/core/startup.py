from pathlib import Path
from app.core.config import settings


class StartupError(RuntimeError):
    pass


def check_artifacts() -> None:
    required = {
        "FAISS index": settings.FAISS_INDEX_PATH,
        "FAISS docstore": settings.FAISS_DOCSTORE_PATH,
        "GMM clustering model": settings.CLUSTER_MODEL_PATH,
        "Cluster assignments": settings.CLUSTER_ASSIGNMENTS_PATH,
        "Processed documents": settings.PROCESSED_DOCS_PATH,
    }

    missing = [
        f"  - {name}: {path}"
        for name, path in required.items()
        if not Path(path).exists()
    ]

    if missing:
        raise StartupError(
            "Required artifacts are missing. Run these scripts first:\n"
            "  python scripts/build_index.py\n"
            "  python scripts/run_clustering.py\n\n"
            "Missing files:\n" + "\n".join(missing)
        )
