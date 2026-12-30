import numpy as np
import pytest
from app.cache.semantic_cache import SemanticCache


def test_semantic_cache_hit_and_miss():
    cache = SemanticCache(threshold=0.75)

    # Unit vector 1
    v1 = np.zeros(64, dtype=np.float32)
    v1[0] = 1.0

    # Query before storing -> miss
    miss = cache.lookup(v1, cluster_id=1)
    assert not miss.hit
    assert miss.dominant_cluster == 1

    # Store query
    cache.store("solar flare question", v1, "Stored result about sun", cluster_id=1)
    assert cache.total_entries == 1

    # Exact query -> hit
    hit = cache.lookup(v1, cluster_id=1)
    assert hit.hit
    assert hit.result == "Stored result about sun"
    assert hit.similarity_score == 1.0

    # Different cluster -> miss (partitioning)
    cross_cluster = cache.lookup(v1, cluster_id=2)
    assert not cross_cluster.hit

    # Orthogonal query in same cluster -> miss (low similarity)
    v2 = np.zeros(64, dtype=np.float32)
    v2[1] = 1.0
    miss_ortho = cache.lookup(v2, cluster_id=1)
    assert not miss_ortho.hit

    # Flush
    cache.flush()
    assert cache.total_entries == 0
