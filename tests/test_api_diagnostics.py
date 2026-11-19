
import pytest
from fastapi.testclient import TestClient

from app import main
from app.cache.semantic_cache import SemanticCache


@pytest.fixture
def test_client(tmp_path, monkeypatch):

    test_cache = SemanticCache(
        db_path=str(tmp_path / "api_test.db")
    )

    monkeypatch.setattr(main, "cache", test_cache)

    def fake_generate(query):
        return {
            "answer": "Python is a programming language.",
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30
        }

    monkeypatch.setattr(
        main.gemini,
        "generate",
        fake_generate
    )

    return TestClient(main.app), test_cache


def test_cache_miss_includes_diagnostics(test_client):

    client, test_cache = test_client

    response = client.post(
        "/query",
        json={"query": "What is Python?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "cache_miss"
    assert data["cache_diagnostic"]["status"] == "miss"
    assert data["cache_diagnostic"]["reason"] == "empty_cache"


def test_cache_hit_includes_diagnostics(test_client):

    client, test_cache = test_client

    test_cache.add(
        query="What is Python?",
        answer="Python is a programming language."
    )

    response = client.post(
        "/query",
        json={"query": "What is Python?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "cache_hit"
    assert data["cache_diagnostic"]["status"] == "hit"

    assert (
        data["cache_diagnostic"]["reason"]
        == "similarity_and_intent_match"
    )
