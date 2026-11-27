import json
from pathlib import Path

from app.cache.equivalence_validator import EquivalenceValidator
from app.embeddings.embedder import Embedder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = (
    PROJECT_ROOT
    / "tests"
    / "data"
    / "benchmark_questions.json"
)


def load_questions():
    with open(
        DATASET_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def test_equivalence_validator_benchmark():

    questions = load_questions()

    validator = EquivalenceValidator()
    embedder = Embedder()

    results = []

    true_positive = 0
    false_positive = 0
    true_negative = 0
    false_negative = 0

    # Cache entries are simulated by all previous questions.
    for current_index, question in enumerate(questions):

        current_query = question["query"]
        expected_hit = question["expected_cache_hit"]

        best_match = None
        best_similarity = 0.0

        current_embedding = embedder.encode(
            current_query
        )

        # Search all previous questions.
        for previous_question in questions[:current_index]:

            previous_query = previous_question["query"]

            previous_embedding = embedder.encode(
                previous_query
            )

            similarity = embedder.similarity(
                current_embedding,
                previous_embedding
            )

            equivalent = validator.are_equivalent(
                current_query,
                previous_query,
                similarity
            )

            if equivalent and similarity > best_similarity:
                best_similarity = similarity
                best_match = previous_query

        actual_hit = best_match is not None

        # Confusion matrix
        if expected_hit and actual_hit:
            true_positive += 1

        elif not expected_hit and actual_hit:
            false_positive += 1

        elif not expected_hit and not actual_hit:
            true_negative += 1

        elif expected_hit and not actual_hit:
            false_negative += 1

        results.append({
            "id": question["id"],
            "query": current_query,
            "expected_hit": expected_hit,
            "actual_hit": actual_hit,
            "matched_query": best_match,
            "similarity": round(
                best_similarity,
                4
            )
        })

    total = len(results)

    precision = (
        true_positive
        / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )

    recall = (
        true_positive
        / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )

    accuracy = (
        (true_positive + true_negative)
        / total
        if total
        else 0.0
    )

    false_positive_rate = (
        false_positive
        / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )

    print("\n")
    print("=" * 60)
    print("EQUIVALENCE VALIDATOR BENCHMARK")
    print("=" * 60)

    print(f"Questions evaluated: {total}")

    print("\nConfusion Matrix")
    print("----------------")
    print(f"True positives:  {true_positive}")
    print(f"False positives: {false_positive}")
    print(f"True negatives:  {true_negative}")
    print(f"False negatives: {false_negative}")

    print("\nMetrics")
    print("-------")
    print(f"Precision:           {precision:.2%}")
    print(f"Recall:              {recall:.2%}")
    print(f"Accuracy:            {accuracy:.2%}")
    print(f"False positive rate: {false_positive_rate:.2%}")

    print("\nFalse Positives")
    print("---------------")

    for result in results:

        if (
            not result["expected_hit"]
            and result["actual_hit"]
        ):

            print(
                f'ID {result["id"]}: '
                f'{result["query"]}'
            )

            print(
                f'  Matched: '
                f'{result["matched_query"]}'
            )

            print(
                f'  Similarity: '
                f'{result["similarity"]}'
            )

    print("\nFalse Negatives")
    print("---------------")

    for result in results:

        if (
            result["expected_hit"]
            and not result["actual_hit"]
        ):

            print(
                f'ID {result["id"]}: '
                f'{result["query"]}'
            )

            print(
                "  No equivalent previous query found"
            )

    print("=" * 60)

    assert total == 100