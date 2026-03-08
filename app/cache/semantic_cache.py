from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from app.core.config import settings


@dataclass
class CacheEntry:

    embedding: np.ndarray  # shape (DIM,), L2-normalised
    query: str  # original query text
    result: str  # stored answer
    cluster_id: int  # dominant GMM cluster
    timestamp: float = field(default_factory=time.time)

    def similarity(self, other_embedding: np.ndarray) -> float:
        return float(np.dot(self.embedding, other_embedding))


@dataclass
class CacheLookupResult:

    hit: bool
    result: Optional[str] = None
    matched_query: Optional[str] = None
    similarity_score: Optional[float] = None
    dominant_cluster: Optional[int] = None


class SemanticCache:
    def __init__(self, threshold: float = settings.CACHE_SIMILARITY_THRESHOLD) -> None:
        self.threshold = threshold

        # Primary store: cluster_id → list of CacheEntry
        # Using a plain dict of lists — simple, inspectable, no dependencies
        self._store: dict[int, list[CacheEntry]] = {}

        # Stats counters
        self._hit_count: int = 0
        self._miss_count: int = 0

        # Thread safety
        self._lock = threading.RLock()

    # ── Core operations

    def lookup(
        self,
        query_embedding: np.ndarray,
        cluster_id: int,
    ) -> CacheLookupResult:
        with self._lock:
            bucket = self._store.get(cluster_id, [])

            best_score = -1.0
            best_entry: Optional[CacheEntry] = None

            for entry in bucket:
                score = entry.similarity(query_embedding)
                if score > best_score:
                    best_score = score
                    best_entry = entry

            if best_score >= self.threshold and best_entry is not None:
                self._hit_count += 1
                return CacheLookupResult(
                    hit=True,
                    result=best_entry.result,
                    matched_query=best_entry.query,
                    similarity_score=round(best_score, 6),
                    dominant_cluster=cluster_id,
                )

            self._miss_count += 1
            return CacheLookupResult(
                hit=False,
                dominant_cluster=cluster_id,
            )

    def store(
        self,
        query: str,
        query_embedding: np.ndarray,
        result: str,
        cluster_id: int,
    ) -> None:
        with self._lock:
            entry = CacheEntry(
                embedding=query_embedding.copy(),  # defensive copy
                query=query,
                result=result,
                cluster_id=cluster_id,
            )
            if cluster_id not in self._store:
                self._store[cluster_id] = []
            self._store[cluster_id].append(entry)

    def flush(self) -> None:
        with self._lock:
            self._store.clear()
            self._hit_count = 0
            self._miss_count = 0

    # ── Stats

    @property
    def total_entries(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._store.values())

    @property
    def hit_count(self) -> int:
        with self._lock:
            return self._hit_count

    @property
    def miss_count(self) -> int:
        with self._lock:
            return self._miss_count

    @property
    def hit_rate(self) -> float:
        with self._lock:
            total = self._hit_count + self._miss_count
            return round(self._hit_count / total, 6) if total > 0 else 0.0

    def stats(self) -> dict:
        with self._lock:
            return {
                "total_entries": self.total_entries,
                "hit_count": self._hit_count,
                "miss_count": self._miss_count,
                "hit_rate": self.hit_rate,
            }

    def bucket_sizes(self) -> dict[int, int]:
        with self._lock:
            return {cid: len(entries) for cid, entries in self._store.items()}


# ── Module-level singleton

_cache: SemanticCache | None = None


def get_cache() -> SemanticCache:
    global _cache
    if _cache is None:
        _cache = SemanticCache()
    return _cache
