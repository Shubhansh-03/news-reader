from __future__ import annotations

import time
from app.cache.semantic_cache import SemanticCache, CacheLookupResult, get_cache
from app.clustering.gmm_clustering import FuzzyClustering, get_clustering
from app.embeddings.embedder import Embedder, get_embedder
from app.vectordb.vector_store import VectorStore, get_vector_store
from app.models.schemas import QueryResponse

# Number of documents to retrieve from FAISS on a cache miss
TOP_K = 5


def _format_result(docs: list[dict]) -> str:
    if not docs:
        return "No relevant documents found."

    parts = []
    for i, doc in enumerate(docs, 1):
        snippet = doc["text"][:300].replace("\n", " ").strip()
        parts.append(
            f"[{i}] ({doc['category']}, score={doc['score']:.3f})\n{snippet}..."
        )

    return "\n\n".join(parts)


class QueryService:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        clustering: FuzzyClustering,
        cache: SemanticCache,
    ) -> None:
        self._embedder = embedder
        self._store = vector_store
        self._clustering = clustering
        self._cache = cache

    def query(self, query_text: str) -> QueryResponse:
        # 1. Embed the query with asymmetric query prefix (search_query: ...)
        embedding = self._embedder.encode_query(query_text)

        # 2. Find dominant cluster (GMM routes via native 64D Matryoshka subvector)
        cluster_id = int(self._clustering.dominant_cluster(embedding.reshape(1, -1))[0])

        # 3. Check cache
        cache_start = time.perf_counter()
        cache_result: CacheLookupResult = self._cache.lookup(embedding, cluster_id)

        if cache_result.hit:
            fetch_time = time.perf_counter() - cache_start
            print(f"[Cache HIT] Time taken to fetch document: {fetch_time * 1000:.2f} ms ({fetch_time:.4f} s)")
            return QueryResponse(
                query=query_text,
                cache_hit=True,
                matched_query=cache_result.matched_query,
                similarity_score=cache_result.similarity_score,
                result=cache_result.result,
                dominant_cluster=cluster_id,
            )

        # 4. Cache miss — retrieve from vector store
        miss_start = time.perf_counter()
        docs = self._store.search(embedding, top_k=TOP_K)
        result = _format_result(docs)
        fetch_time = time.perf_counter() - miss_start
        print(f"[Cache MISS] Time taken to fetch document: {fetch_time * 1000:.2f} ms ({fetch_time:.4f} s)")

        # 5. Store in cache for future queries
        self._cache.store(
            query=query_text,
            query_embedding=embedding,
            result=result,
            cluster_id=cluster_id,
        )

        return QueryResponse(
            query=query_text,
            cache_hit=False,
            matched_query=None,
            similarity_score=None,
            result=result,
            dominant_cluster=cluster_id,
        )


# ── Convenience function using production singletons


def process_query(query_text: str) -> QueryResponse:
    service = QueryService(
        embedder=get_embedder(),
        vector_store=get_vector_store(),
        clustering=get_clustering(),
        cache=get_cache(),
    )
    return service.query(query_text)
