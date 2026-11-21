import pytest

from app import main
from app.cache.semantic_cache import SemanticCache
from app.monitoring.cost import CostTracker


@pytest.fixture
def test_client(tmp_path, monkeypatch):

    # Create an isolated cache database for the test
    test_cache = SemanticCache(
        db_path=str(tmp_path / "api_test.db")
    )

    # Replace the production cache with the isolated test cache
    monkeypatch.setattr(
        main,
        "cache",
        test_cache
    )

    # Use pricing for the fake models used by the tests
    test_cost_tracker = CostTracker(
        model_pricing={
            "small-model": {
                "input": 0.30,
                "output": 2.50
            },
            "large-model": {
                "input": 0.30,
                "output": 2.50
            }
        }
    )

    # Replace the production cost tracker with the test tracker
    monkeypatch.setattr(
        main,
        "cost_tracker",
        test_cost_tracker
    )

    # Replace real RAG generation with a controlled fake response
    def fake_generate(query):

        return {
            "answer": "Python is a programming language.",
            "sources": [],
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
            "model": "small-model",
            "model_type": "small",
            "complexity_score": 0
        }

    monkeypatch.setattr(
        main.rag,
        "generate",
        fake_generate
    )

    from fastapi.testclient import TestClient

    return TestClient(main.app)


def test_cache_miss_includes_diagnostics(test_client):

    response = test_client.post(
        "/query",
        json={
            "query": "What is Python?"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "cache_miss"

    assert "cache_diagnostic" in data

    assert data["cache_diagnostic"]["status"] == "miss"

    assert data["cache_diagnostic"]["reason"] == "empty_cache"


def test_cache_hit_includes_diagnostics(test_client):

    # First request creates the cache entry
    first_response = test_client.post(
        "/query",
        json={
            "query": "What is Python?"
        }
    )

    assert first_response.status_code == 200

    # Second request should use the cached answer
    second_response = test_client.post(
        "/query",
        json={
            "query": "What is Python?"
        }
    )

    assert second_response.status_code == 200

    data = second_response.json()

    assert data["status"] == "cache_hit"

    assert "cache_diagnostic" in data

    assert data["cache_diagnostic"]["status"] == "hit"

    assert (
        data["cache_diagnostic"]["reason"]
        == "similarity_and_intent_match"
    )


def test_api_exposes_routing_information(test_client):

    response = test_client.post(
        "/query",
        json={
            "query": "What is Python?"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "cache_miss"

    assert "model" in data

    assert "model_type" in data

    assert "complexity_score" in data

    assert data["model"] == "small-model"

    assert data["model_type"] == "small"

    assert data["complexity_score"] == 0