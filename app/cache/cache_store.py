import sqlite3
import json
import numpy as np


class CacheStore:

    def __init__(self, db_path="cache.db"):
        self.db_path = db_path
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
                    generation_cost REAL DEFAULT 0.0
                )
            """)

            conn.commit()

    def add(
        self,
        query,
        normalized_query,
        embedding,
        answer,
        generation_cost=0.0
    ):

        embedding_json = json.dumps(
            np.asarray(embedding).tolist()
        )

        with self._connect() as conn:

            conn.execute(
                """
                INSERT INTO cache_entries
                (
                    query,
                    normalized_query,
                    embedding,
                    answer,
                    generation_cost
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    query,
                    normalized_query,
                    embedding_json,
                    answer,
                    generation_cost
                )
            )

            conn.commit()

    def get_all(self):

        with self._connect() as conn:

            cursor = conn.execute(
                """
                SELECT
                    id,
                    query,
                    normalized_query,
                    embedding,
                    answer,
                    generation_cost
                FROM cache_entries
                """
            )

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
