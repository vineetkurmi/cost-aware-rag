
import time
import numpy as np
import pytest

from app.cache.cache_store import CacheStore


def test_cache_entry_expires(tmp_path):
    store = CacheStore(
        db_path=str(tmp_path / "expiration_test.db"),
        ttl_seconds=2
    )

    store.add(
        "What is machine learning?",
        "what is machine learning?",
        np.array([0.1, 0.2, 0.3]),
        "Machine learning is a branch of AI."
    )

    assert len(store.get_all()) == 1

    time.sleep(3)

    assert len(store.get_all()) == 0


def test_add_removes_expired_entries(tmp_path):
    store = CacheStore(
        db_path=str(tmp_path / "cleanup_test.db"),
        ttl_seconds=2
    )

    store.add(
        "Old query",
        "old query",
        np.array([0.1, 0.2, 0.3]),
        "Old answer"
    )

    time.sleep(3)

    store.add(
        "New query",
        "new query",
        np.array([0.3, 0.4, 0.5]),
        "New answer"
    )

    entries = store.get_all()

    assert len(entries) == 1
    assert entries[0]["query"] == "New query"


def test_cache_never_expires_when_ttl_is_none(tmp_path):
    store = CacheStore(
        db_path=str(tmp_path / "no_expiration.db"),
        ttl_seconds=None
    )

    store.add(
        "Permanent query",
        "permanent query",
        np.array([0.1, 0.2, 0.3]),
        "Permanent answer"
    )

    time.sleep(1)

    assert len(store.get_all()) == 1
    assert store.delete_expired() == 0


def test_invalid_ttl_raises_error(tmp_path):
    with pytest.raises(ValueError):
        CacheStore(
            db_path=str(tmp_path / "invalid_ttl.db"),
            ttl_seconds=0
        )
