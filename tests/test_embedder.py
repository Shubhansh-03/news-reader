import numpy as np
import pytest
from app.embeddings.embedder import Embedder
from app.core.config import settings


def test_slice_to_mrl_2d():
    # 5 random vectors of 768 dimensions
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(5, 768)).astype(np.float32)

    sliced = Embedder.slice_to_mrl(vecs, dim=64)
    assert sliced.shape == (5, 64)
    norms = np.linalg.norm(sliced, axis=1)
    np.testing.assert_allclose(norms, np.ones(5), atol=1e-5)


def test_slice_to_mrl_1d():
    rng = np.random.default_rng(42)
    vec = rng.normal(size=(768,)).astype(np.float32)

    sliced = Embedder.slice_to_mrl(vec, dim=64)
    assert sliced.shape == (64,)
    norm = np.linalg.norm(sliced)
    np.testing.assert_allclose(norm, 1.0, atol=1e-5)


def test_embedder_offline_encoding():
    embedder = Embedder()
    vec = embedder.encode_query("test offline query")
    assert vec.shape == (settings.EMBEDDING_DIM,)
    assert isinstance(vec, np.ndarray)
    np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-5)
