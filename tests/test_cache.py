
from app.cache.semantic_cache import SemanticCache


# Initialize semantic cache
cache = SemanticCache(threshold=0.80)


# Store the first query and answer
cache.add(
    "What is machine learning?",
    "Machine learning allows computers to learn from data."
)


# Test 1: Similar query
query = "Explain machine learning"

result, score = cache.search(query)

if result:
    print("CACHE HIT")
    print("Matched query:", result["query"])
    print("Answer:", result["answer"])
    print("Similarity:", score)

else:
    print("CACHE MISS")
    print("Similarity:", score)


# Test 2: Unrelated query
query = "How to cook biryani?"

result, score = cache.search(query)

if result:
    print("\nCACHE HIT")
    print("Answer:", result["answer"])
    print("Similarity:", score)

else:
    print("\nCACHE MISS")
    print("Similarity:", score)


# Display cache statistics
print("\n--- Cache Statistics ---")

print("Total hits:", cache.hits)
print("Total misses:", cache.misses)

total = cache.hits + cache.misses

if total > 0:
    hit_rate = (cache.hits / total) * 100
    print("Cache hit rate:", hit_rate, "%")
