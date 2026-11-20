from fastapi.testclient import TestClient

from app import main
from app.cache.semantic_cache import SemanticCache


def test_cache_avoids_second_generation(
    tmp_path,
    monkeypatch
):

    # Create an isolated empty cache for this test
    test_cache = SemanticCache(
        db_path=str(tmp_path / "integration_test.db")
    )

    monkeypatch.setattr(
        main,
        "cache",
        test_cache
    )

    generation_calls = []

    def fake_generate(query):

        generation_calls.append(query)

        return {
            "answer": (
                "Machine learning enables computers "
                "to learn patterns from data."
            ),
            "sources": [],
            "input_tokens": 100,
            "output_tokens": 30,
            "total_tokens": 130
        }

    # Replace the real RAG generation with our controlled test function
    monkeypatch.setattr(
        main.rag,
        "generate",
        fake_generate
    )

    client = TestClient(main.app)

    # First request

    first_response = client.post(
        "/query",
        json={
            "query": "What is machine learning?"
        }
    )

    assert first_response.status_code == 200

    first_data = first_response.json()

    assert first_data["status"] == "cache_miss"

    # Second semantically similar request

    second_response = client.post(
        "/query",
        json={
            "query": "Explain machine learning"
        }
    )

    assert second_response.status_code == 200

    second_data = second_response.json()

    assert second_data["status"] == "cache_hit"


    # RAG generation should happen only once

    assert len(generation_calls) == 1

    # The second request should save the first
    # generation cost

    assert second_data["estimated_saved_cost_usd"] > 0

    print("\nFirst request:")
    print(first_data)

    print("\nSecond request:")
    print(second_data)

    print("\nGeneration calls:")
    print(generation_calls)