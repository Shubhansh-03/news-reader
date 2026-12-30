from unittest.mock import MagicMock
import numpy as np
import pytest
from app.services.query_service import QueryService
from app.cache.semantic_cache import SemanticCache


def test_query_service_cache_hit_and_miss_timing(capsys):
    # Setup mocks
    mock_embedder = MagicMock()
    # Unit vector dummy embedding
    vec = np.zeros(64, dtype=np.float32)
    vec[0] = 1.0
    mock_embedder.encode_query.return_value = vec

    mock_clustering = MagicMock()
    mock_clustering.dominant_cluster.return_value = np.array([0])

    mock_store = MagicMock()
    mock_store.search.return_value = [
        {"text": "Sample document content", "category": "sci.space", "score": 0.95}
    ]

    cache = SemanticCache(threshold=0.75)
    service = QueryService(
        embedder=mock_embedder,
        vector_store=mock_store,
        clustering=mock_clustering,
        cache=cache,
    )

    # First query -> Cache MISS
    response_miss = service.query("test space query")
    captured_miss = capsys.readouterr().out
    assert not response_miss.cache_hit
    assert "[Cache MISS] Time taken to fetch document:" in captured_miss

    # Second query -> Cache HIT
    response_hit = service.query("test space query")
    captured_hit = capsys.readouterr().out
    assert response_hit.cache_hit
    assert "[Cache HIT] Time taken to fetch document:" in captured_hit
