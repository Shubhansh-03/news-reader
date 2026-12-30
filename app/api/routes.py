from fastapi import APIRouter
from fastapi.responses import RedirectResponse
from app.models.schemas import QueryRequest, QueryResponse, CacheStats
from app.services.query_service import process_query
from app.cache.semantic_cache import get_cache

router = APIRouter()


@router.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "message": "Service is healthy"}

@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    return process_query(request.query)


@router.get("/cache/stats", response_model=CacheStats)
def cache_stats() -> CacheStats:
    return CacheStats(**get_cache().stats())


@router.delete("/cache", status_code=200)
def flush_cache() -> dict:
    get_cache().flush()
    return {"message": "Cache flushed successfully.", "status": "ok"}
