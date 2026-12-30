from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from app.main import create_app
from app.models.schemas import QueryResponse


@pytest.fixture
def client():
    with patch("app.main.check_artifacts"):
        with patch("app.embeddings.embedder.get_embedder"):
            with patch("app.vectordb.vector_store.get_vector_store"):
                with patch("app.clustering.gmm_clustering.get_clustering"):
                    app = create_app()
                    with TestClient(app) as test_client:
                        yield test_client


def test_cache_stats(client):
    response = client.get("/cache/stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_entries" in data
    assert "hit_rate" in data


def test_flush_cache(client):
    response = client.delete("/cache")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_endpoint(client):
    mock_resp = QueryResponse(
        query="test",
        cache_hit=False,
        result="Mock result",
        dominant_cluster=0,
    )
    with patch("app.api.routes.process_query", return_value=mock_resp):
        response = client.post("/query", json={"query": "test query"})
        assert response.status_code == 200
        data = response.json()
        assert data["cache_hit"] is False
        assert data["dominant_cluster"] == 0
