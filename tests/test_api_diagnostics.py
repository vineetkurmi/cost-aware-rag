import pytest

from app import main
from app.cache.semantic_cache import SemanticCache


@pytest.fixture
def test_client(tmp_path, monkeypatch):

    test_cache = SemanticCache(
        db_path=str(tmp_path / "api_test.db")
    )

    monkeypatch.setattr(
        main,
        "cache",
        test_cache
    )

    def fake_generate(query):

        return {
            "answer": "Python is a programming language.",
            "sources": [],
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30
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

    assert "answer" in data


def test_cache_hit_includes_diagnostics(test_client):

    # First request creates the cache entry
    first_response = test_client.post(
        "/query",
        json={
            "query": "What is Python?"
        }
    )

    assert first_response.status_code == 200

    # Second request should hit the semantic cache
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

    assert data["answer"] == "Python is a programming language."