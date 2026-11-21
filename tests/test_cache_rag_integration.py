from fastapi.testclient import TestClient

from app import main
from app.cache.semantic_cache import SemanticCache
from app.monitoring.cost import CostTracker


def test_cache_avoids_second_generation(
    tmp_path,
    monkeypatch
):

    # Create an isolated empty cache for this test
    test_cache = SemanticCache(
        db_path=str(tmp_path / "integration_test.db")
    )

    # Replace the production cache with the isolated test cache
    monkeypatch.setattr(
        main,
        "cache",
        test_cache
    )

    # Use pricing for the fake model used by the test
    test_cost_tracker = CostTracker(
        model_pricing={
            "small-model": {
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

    generation_calls = []

    # Replace real RAG generation with a controlled fake generator
    def fake_generate(query):

        generation_calls.append(query)

        return {
            "answer": (
                "Machine learning enables computers "
                "to learn patterns from data."
            ),
            "sources": [],
            "model": "small-model",
            "model_type": "small",
            "complexity_score": 0,
            "input_tokens": 100,
            "output_tokens": 30,
            "total_tokens": 130
        }

    # Replace the real RAG generator
    monkeypatch.setattr(
        main.rag,
        "generate",
        fake_generate
    )

    client = TestClient(main.app)

    # First request should generate a new answer
    first_response = client.post(
        "/query",
        json={
            "query": "What is machine learning?"
        }
    )

    assert first_response.status_code == 200

    first_data = first_response.json()

    assert first_data["status"] == "cache_miss"

    # The first request should call the generator
    assert len(generation_calls) == 1

    # Second request should use the cache
    second_response = client.post(
        "/query",
        json={
            "query": "What is machine learning?"
        }
    )

    assert second_response.status_code == 200

    second_data = second_response.json()

    assert second_data["status"] == "cache_hit"

    # The generator should NOT be called a second time
    assert len(generation_calls) == 1

    # The cached answer should match the generated answer
    assert (
        second_data["answer"]
        == first_data["answer"]
    )

    # The cache hit should report saved cost
    assert (
        "estimated_saved_cost_usd"
        in second_data
    )

    assert (
        second_data["estimated_saved_cost_usd"]
        > 0
    )