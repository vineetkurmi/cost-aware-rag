
import json
from pathlib import Path

from app.cache.semantic_cache import SemanticCache


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "tests" / "data" / "cache_test_cases.json"


def evaluate_cache():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    # Load the embedding model only once
    cache = SemanticCache(threshold=0.80)

    tp = fp = tn = fn = 0

    print(f"\nTotal test cases: {len(test_cases)}")

    for index, case in enumerate(test_cases, start=1):

        # Clear previous test data, keeping the loaded model
        cache.cache.clear()

        cache.add(
            query=case["cached_query"],
            answer="Reference answer"
        )

        result, similarity = cache.search(case["new_query"])

        predicted = "hit" if result is not None else "miss"
        expected = case["expected"]

        if expected == "hit" and predicted == "hit":
            tp += 1
        elif expected == "miss" and predicted == "hit":
            fp += 1
        elif expected == "miss" and predicted == "miss":
            tn += 1
        else:
            fn += 1

        print(
            f"{index:02d}. "
            f"Expected: {expected.upper():4} | "
            f"Predicted: {predicted.upper():4} | "
            f"Similarity: {similarity:.4f} | "
            f"{'PASS' if predicted == expected else 'FAIL'}"
        )

    total = len(test_cases)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    accuracy = (tp + tn) / total if total else 0
    fpr = fp / (fp + tn) if fp + tn else 0

    print("\n========== CONFUSION MATRIX ==========")
    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"True Negatives:  {tn}")
    print(f"False Negatives: {fn}")

    print("\n========== EVALUATION RESULTS ==========")
    print(f"Precision:           {precision * 100:.2f}%")
    print(f"Recall:              {recall * 100:.2f}%")
    print(f"Accuracy:            {accuracy * 100:.2f}%")
    print(f"False Positive Rate: {fpr * 100:.2f}%")

    print(f"\nCorrect predictions: {tp + tn}/{total}")
    print(f"Incorrect predictions: {fp + fn}/{total}")


if __name__ == "__main__":
    evaluate_cache()
