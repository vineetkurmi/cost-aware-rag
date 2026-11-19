
from app.embeddings.embedder import Embedder
from app.cache.intent_validator import IntentValidator
from app.cache.query_normalizer import QueryNormalizer
from app.cache.cache_store import CacheStore


class SemanticCache:

    def __init__(self, threshold=0.80, db_path="cache.db"):

        self.embedder = Embedder()
        self.intent_validator = IntentValidator()
        self.normalizer = QueryNormalizer()

        self.threshold = threshold

        # SQLite persistent storage
        self.cache = CacheStore(db_path)

        # Cache statistics
        self.hits = 0
        self.misses = 0

        # Information about the most recent search
        self.last_search_info = {
            "status": "not_searched",
            "reason": None,
            "best_similarity": 0.0,
            "threshold": self.threshold
        }

    def add(self, query, answer, generation_cost=0.0):

        normalized_query = self.normalizer.normalize(query)

        embedding = self.embedder.encode(normalized_query)

        self.cache.add(
            query=query,
            normalized_query=normalized_query,
            embedding=embedding,
            answer=answer,
            generation_cost=generation_cost
        )

    def search(self, query):

        entries = self.cache.get_all()

        # Case 1: Cache is empty
        if not entries:

            self.misses += 1

            self.last_search_info = {
                "status": "miss",
                "reason": "empty_cache",
                "best_similarity": 0.0,
                "threshold": self.threshold
            }

            return None, 0.0

        normalized_query = self.normalizer.normalize(query)

        query_embedding = self.embedder.encode(normalized_query)

        best_match = None
        best_score = -1
        best_similarity = -1

        intent_mismatch = False

        # Compare query with every stored cache entry
        for item in entries:

            score = self.embedder.similarity(
                query_embedding,
                item["embedding"]
            )

            if score > best_similarity:
                best_similarity = score

            # Skip entries below similarity threshold
            if score < self.threshold:
                continue

            # Validate whether both queries have compatible intent
            compatible = self.intent_validator.is_compatible(
                query,
                item["query"]
            )

            if compatible and score > best_score:

                best_score = score
                best_match = item

            elif not compatible:

                intent_mismatch = True

        # Case 2: Compatible cache entry found
        if best_match is not None:

            self.hits += 1

            self.last_search_info = {
                "status": "hit",
                "reason": "similarity_and_intent_match",
                "best_similarity": round(best_score, 4),
                "threshold": self.threshold
            }

            return best_match, best_score

        # Case 3: No compatible cache entry found
        self.misses += 1

        reason = (
            "intent_mismatch"
            if intent_mismatch
            else "low_similarity"
        )

        self.last_search_info = {
            "status": "miss",
            "reason": reason,
            "best_similarity": round(max(best_similarity, 0), 4),
            "threshold": self.threshold
        }

        return None, best_similarity