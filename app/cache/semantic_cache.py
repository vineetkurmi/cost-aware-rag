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

        self.hits = 0
        self.misses = 0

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

        if not entries:
            self.misses += 1
            return None, 0.0

        normalized_query = self.normalizer.normalize(query)

        query_embedding = self.embedder.encode(normalized_query)

        best_match = None
        best_score = -1
        best_similarity = -1

        for item in entries:

            score = self.embedder.similarity(
                query_embedding,
                item["embedding"]
            )

            if score > best_similarity:
                best_similarity = score

            if score < self.threshold:
                continue

            compatible = self.intent_validator.is_compatible(
                query,
                item["query"]
            )

            if compatible and score > best_score:
                best_score = score
                best_match = item

        if best_match is not None:
            self.hits += 1
            return best_match, best_score

        self.misses += 1
        return None, best_similarity