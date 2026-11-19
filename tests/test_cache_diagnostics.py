
import numpy as np

from app.cache.semantic_cache import SemanticCache


def test_empty_cache_diagnostic(tmp_path):

    cache = SemanticCache(
        db_path=str(tmp_path / "empty.db")
    )

    result, similarity = cache.search("What is Python?")

    assert result is None
    assert similarity == 0.0

    assert cache.last_search_info["status"] == "miss"
    assert cache.last_search_info["reason"] == "empty_cache"


def test_low_similarity_diagnostic(tmp_path):

    cache = SemanticCache(
        db_path=str(tmp_path / "low_similarity.db")
    )

    cache.embedder.encode = lambda text: np.array([1.0, 0.0])
    cache.embedder.similarity = lambda a, b: float(np.dot(a, b))

    cache.cache.add(
        query="What is Python?",
        normalized_query="what is python?",
        embedding=np.array([0.0, 1.0]),
        answer="Python is a programming language."
    )

    result, similarity = cache.search("How to cook rice?")

    assert result is None
    assert cache.last_search_info["reason"] == "low_similarity"


def test_intent_mismatch_diagnostic(tmp_path):

    cache = SemanticCache(
        db_path=str(tmp_path / "intent_mismatch.db")
    )

    cache.embedder.encode = lambda text: np.array([1.0, 0.0])
    cache.embedder.similarity = lambda a, b: 0.95

    cache.intent_validator.is_compatible = lambda a, b: False

    cache.cache.add(
        query="What are the advantages of Python?",
        normalized_query="what are the advantages of python?",
        embedding=np.array([1.0, 0.0]),
        answer="Python has several advantages."
    )

    result, similarity = cache.search(
        "What are the disadvantages of Python?"
    )

    assert result is None
    assert cache.last_search_info["reason"] == "intent_mismatch"


def test_successful_cache_hit_diagnostic(tmp_path):

    cache = SemanticCache(
        db_path=str(tmp_path / "successful_hit.db")
    )

    cache.embedder.encode = lambda text: np.array([1.0, 0.0])
    cache.embedder.similarity = lambda a, b: 0.95

    cache.intent_validator.is_compatible = lambda a, b: True

    cache.cache.add(
        query="What is Python?",
        normalized_query="what is python?",
        embedding=np.array([1.0, 0.0]),
        answer="Python is a programming language."
    )

    result, similarity = cache.search("Explain Python")

    assert result is not None
    assert cache.last_search_info["status"] == "hit"
    assert cache.last_search_info["reason"] == "similarity_and_intent_match"