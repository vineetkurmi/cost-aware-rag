import json

from app.cache.semantic_cache import SemanticCache


DATASET_PATH = "tests/data/cache_test_cases.json"

THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90]


def load_dataset():
    with open(DATASET_PATH, "r") as f:
        return json.load(f)


def evaluate_threshold(cache, threshold, test_cases):

    cache.threshold = threshold

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for case in test_cases:

        # Make every test independent.
        cache.cache.clear()
        cache.hits = 0
        cache.misses = 0

        cache.add(
            query=case["cached_query"],
            answer="Test cached answer"
        )

        result, similarity = cache.search(
            case["new_query"]
        )

        predicted_hit = result is not None
        expected_hit = case["expected"].lower() == "hit"

        if expected_hit and predicted_hit:
            tp += 1

        elif not expected_hit and not predicted_hit:
            tn += 1

        elif not expected_hit and predicted_hit:
            fp += 1

        elif expected_hit and not predicted_hit:
            fn += 1

    total = tp + tn + fp + fn

    precision = (
        tp / (tp + fp) * 100
        if (tp + fp) > 0
        else 0
    )

    recall = (
        tp / (tp + fn) * 100
        if (tp + fn) > 0
        else 0
    )

    accuracy = (
        (tp + tn) / total * 100
        if total > 0
        else 0
    )

    false_positive_rate = (
        fp / (fp + tn) * 100
        if (fp + tn) > 0
        else 0
    )

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "false_positive_rate": false_positive_rate,
    }


def main():

    test_cases = load_dataset()

    # Load the embedding model only once.
    cache = SemanticCache(threshold=0.80)

    print("\n========== THRESHOLD EVALUATION ==========\n")

    print(
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'Accuracy':<12}"
        f"{'FPR':<12}"
    )

    print("-" * 60)

    for threshold in THRESHOLDS:

        result = evaluate_threshold(
            cache,
            threshold,
            test_cases
        )

        print(
            f"{result['threshold']:<12.2f}"
            f"{result['precision']:<12.2f}"
            f"{result['recall']:<12.2f}"
            f"{result['accuracy']:<12.2f}"
            f"{result['false_positive_rate']:<12.2f}"
        )

    print("\n==========================================\n")


if __name__ == "__main__":
    main()
