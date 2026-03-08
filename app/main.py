from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.core.config import settings
from app.core.startup import check_artifacts, StartupError
from app.api.routes import router


@asynccontextmanager
async def lifespan(application: FastAPI):
    try:
        check_artifacts()
    except StartupError as e:
        # Print clearly — uvicorn will still start but /health will 503
        print(f"\n{'=' * 60}")
        print("STARTUP ERROR — artifacts missing:")
        print(str(e))
        print(f"{'=' * 60}\n")
        raise

    # Pre-warm singletons so first request isn't slow
    from app.embeddings.embedder import get_embedder
    from app.vectordb.vector_store import get_vector_store
    from app.clustering.gmm_clustering import get_clustering

    print("Loading models into memory...")
    get_embedder()
    get_vector_store()
    get_clustering()
    print("✓ All models loaded. API ready.")

    yield  # server runs here

    print("Shutting down.")


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.APP_TITLE,
        version=settings.APP_VERSION,
        debug=settings.DEBUG,
        description=(
            "Semantic search over the 20 Newsgroups corpus. "
            "Fuzzy GMM clustering + hand-rolled semantic cache."
        ),
        lifespan=lifespan,
    )
    application.include_router(router)
    return application

app = create_app()

