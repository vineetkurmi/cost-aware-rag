
from app.cache.semantic_cache import SemanticCache


def evaluate_cache():

    cache = SemanticCache(threshold=0.80)

    # Add reference queries to the cache
    cache.add(
        "What is machine learning?",
        "Machine learning is a branch of AI."
    )

    cache.add(
        "What are the advantages of Python?",
        "Python is easy to learn and has a large ecosystem."
    )

    # Expected HIT cases
    positive_cases = [
        "Explain machine learning",
        "Can you tell me what machine learning is?",
        "What is Python and what are its advantages?"
    ]

    # Expected MISS cases
    negative_cases = [
        "What are the disadvantages of machine learning?",
        "How does deep learning work?",
        "What are the disadvantages of Python?"
    ]

    true_positive = 0
    false_negative = 0
    true_negative = 0
    false_positive = 0

    print("\n--- Positive Cases ---")

    for query in positive_cases:

        result, similarity = cache.search(query)
        hit = result is not None

        print(f"\nQuery: {query}")
        print(f"Hit: {hit}")
        print(f"Similarity: {similarity:.4f}")

        if hit:
            true_positive += 1
        else:
            false_negative += 1

    print("\n--- Negative Cases ---")

    for query in negative_cases:

        result, similarity = cache.search(query)
        hit = result is not None

        print(f"\nQuery: {query}")
        print(f"Hit: {hit}")
        print(f"Similarity: {similarity:.4f}")

        if hit:
            false_positive += 1
        else:
            true_negative += 1

    # Calculate evaluation metrics
    total = (
        true_positive +
        false_positive +
        true_negative +
        false_negative
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0 else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0 else 0
    )

    accuracy = (
        (true_positive + true_negative) / total
        if total > 0 else 0
    )

    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative > 0 else 0
    )

    print("\n--- Confusion Matrix ---")
    print(f"True Positives: {true_positive}")
    print(f"False Positives: {false_positive}")
    print(f"True Negatives: {true_negative}")
    print(f"False Negatives: {false_negative}")

    print("\n--- Evaluation Metrics ---")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"False Positive Rate: {false_positive_rate * 100:.2f}%")


if __name__ == "__main__":
    evaluate_cache()
