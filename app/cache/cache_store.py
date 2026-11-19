
import sqlite3
import json
import numpy as np
import time


class CacheStore:

    def __init__(self, db_path="cache.db", ttl_seconds=86400):
        self.db_path = db_path
        self.ttl_seconds = ttl_seconds

        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("TTL must be positive or None")

        self._create_table()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _create_table(self):
        with self._connect() as conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    generation_cost REAL DEFAULT 0.0,
                    created_at REAL NOT NULL
                )
            """)

            columns = [
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(cache_entries)"
                ).fetchall()
            ]

            if "created_at" not in columns:
                conn.execute("""
                    ALTER TABLE cache_entries
                    ADD COLUMN created_at REAL NOT NULL DEFAULT 0
                """)

                conn.execute(
                    """
                    UPDATE cache_entries
                    SET created_at = ?
                    WHERE created_at = 0
                    """,
                    (time.time(),)
                )

            conn.commit()

    def add(
        self,
        query,
        normalized_query,
        embedding,
        answer,
        generation_cost=0.0
    ):

        # Remove expired entries before inserting a new entry
        self.delete_expired()

        embedding_json = json.dumps(
            np.asarray(embedding).tolist()
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cache_entries (
                    query,
                    normalized_query,
                    embedding,
                    answer,
                    generation_cost,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    query,
                    normalized_query,
                    embedding_json,
                    answer,
                    generation_cost,
                    time.time()
                )
            )

            conn.commit()

    def delete_expired(self):

        if self.ttl_seconds is None:
            return 0

        cutoff = time.time() - self.ttl_seconds

        with self._connect() as conn:
            cursor = conn.execute(
                """
                DELETE FROM cache_entries
                WHERE created_at < ?
                """,
                (cutoff,)
            )

            deleted = cursor.rowcount
            conn.commit()

        return deleted

    def get_all(self):

        if self.ttl_seconds is None:
            query = """
                SELECT id, query, normalized_query,
                       embedding, answer, generation_cost
                FROM cache_entries
            """
            params = ()

        else:
            cutoff = time.time() - self.ttl_seconds

            query = """
                SELECT id, query, normalized_query,
                       embedding, answer, generation_cost
                FROM cache_entries
                WHERE created_at >= ?
            """
            params = (cutoff,)

        with self._connect() as conn:
            cursor = conn.execute(query, params)
            rows = cursor.fetchall()

        entries = []

        for row in rows:
            entries.append({
                "id": row[0],
                "query": row[1],
                "normalized_query": row[2],
                "embedding": np.array(
                    json.loads(row[3]),
                    dtype=np.float32
                ),
                "answer": row[4],
                "generation_cost": row[5]
            })

        return entries

    def clear(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM cache_entries")
            conn.commit()
