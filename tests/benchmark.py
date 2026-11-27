import json
import tempfile
import time
from pathlib import Path

from app.cache.semantic_cache import SemanticCache
from app.rag.quality_evaluator import QualityEvaluator
from app.rag.retrieval import Retriever
from app.routing.router import QueryRouter


PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_FILE = (
    PROJECT_ROOT
    / "tests"
    / "data"
    / "benchmark_questions.json"
)

QUALITY_QUESTIONS_FILE = (
    PROJECT_ROOT
    / "tests"
    / "data"
    / "quality_test_cases.json"
)

MODEL_PRICING = {
    "small": {
        "input": 0.30,
        "output": 2.50
    },
    "large": {
        "input": 0.75,
        "output": 3.75
    }
}


class FakeModel:

    def __init__(
        self,
        model_name,
        input_tokens,
        output_tokens,
        latency
    ):
        self.model_name = model_name
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.latency = latency

    def generate(self, query):

        time.sleep(self.latency)

        return {
            "model": self.model_name,
            "answer": (
                f"Generated answer for: {query}"
            ),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": (
                self.input_tokens
                + self.output_tokens
            )
        }

    def generate_quality_answer(self, query):

        time.sleep(self.latency)

        simple_answers = {
            "What is machine learning?": (
                "Machine learning is a branch of artificial intelligence "
                "that enables computers to learn patterns from data."
            ),
            "What is supervised learning?": (
                "Supervised learning is a type of machine learning that "
                "uses labeled data to train a model."
            ),
            "What is unsupervised learning?": (
                "Unsupervised learning is a type of machine learning that "
                "uses unlabeled data to discover patterns."
            ),
            "What is deep learning?": (
                "Deep learning is a type of machine learning that uses "
                "neural networks with multiple layers."
            ),
            "What is the difference between supervised and unsupervised learning?": (
                "Supervised learning uses labeled data, while unsupervised "
                "learning uses unlabeled data."
            ),
            "What is the difference between machine learning and deep learning?": (
                "Machine learning is a broader field, while deep learning "
                "is a type of machine learning that uses neural networks "
                "with multiple layers."
            ),
            "How are neural networks related to deep learning?": (
                "Deep learning uses neural networks, especially neural "
                "networks with multiple layers."
            ),
            "What type of data does supervised learning require?": (
                "Supervised learning requires labeled data for training."
            ),
            "What is a neural network?": (
                "A neural network is a machine learning model that learns "
                "patterns from data."
            ),
            "What is overfitting in machine learning?": (
                "Overfitting occurs when a model learns the training data "
                "too closely and performs poorly on unseen data."
            )
        }

        complex_answers = {
            "Compare supervised and unsupervised learning and explain the main differences between them.": (
                "Supervised learning uses labeled data to train a model, "
                "while unsupervised learning uses unlabeled data to discover "
                "patterns. Supervised learning learns from known target "
                "outputs, whereas unsupervised learning identifies structure "
                "without predefined labels."
            ),
            "Analyze the differences between machine learning and deep learning and explain when each approach is useful.": (
                "Machine learning is a broad field that includes methods such "
                "as decision trees and linear models, while deep learning is "
                "a subset of machine learning based on neural networks with "
                "multiple layers. Traditional machine learning is often useful "
                "for structured data and smaller datasets, while deep learning "
                "is useful for complex data such as images, audio, and text."
            ),
            "Compare supervised learning and unsupervised learning, including their data requirements, training process, and typical applications.": (
                "Supervised learning requires labeled data and trains a model "
                "to predict known targets. Unsupervised learning does not "
                "require labeled targets and instead discovers patterns or "
                "groups in the data. Supervised learning is commonly used for "
                "classification and regression, while unsupervised learning "
                "is commonly used for clustering and pattern discovery."
            ),
            "Analyze the advantages and disadvantages of deep learning compared with traditional machine learning approaches.": (
                "Deep learning can automatically learn complex representations "
                "and performs well on large-scale images, text, and audio data. "
                "Its disadvantages include higher computational cost, greater "
                "data requirements, longer training time, and lower "
                "interpretability. Traditional machine learning is often "
                "cheaper and easier to interpret for structured data."
            ),
            "Compare neural networks and traditional machine learning methods and explain their differences in learning patterns from data.": (
                "Neural networks learn layered representations of patterns "
                "through connected computational units, while traditional "
                "machine learning methods often rely more on manually selected "
                "features and simpler model structures. Neural networks can "
                "learn complex patterns from large datasets, whereas "
                "traditional methods can be more efficient for smaller or "
                "structured datasets."
            )
        }

        if query in complex_answers:

            if self.model_name == "large":
                answer = complex_answers[query]

            else:
                answer = (
                    "This is a complex machine learning question involving "
                    "multiple concepts."
                )

        else:

            answer = simple_answers.get(
                query,
                "No answer available."
            )

        return {
            "model": self.model_name,
            "answer": answer,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": (
                self.input_tokens
                + self.output_tokens
            )
        }


def load_questions():

    with open(
        QUESTIONS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def calculate_cost(
    input_tokens,
    output_tokens,
    model
):

    pricing = MODEL_PRICING[model]

    input_cost = (
        input_tokens / 1_000_000
    ) * pricing["input"]

    output_cost = (
        output_tokens / 1_000_000
    ) * pricing["output"]

    return input_cost + output_cost


def calculate_cache_metrics(results):

    true_positive = 0
    false_positive = 0
    true_negative = 0
    false_negative = 0

    for result in results:

        expected_hit = result["expected_hit"]
        actual_hit = result["actual_hit"]

        if expected_hit and actual_hit:
            true_positive += 1

        elif not expected_hit and actual_hit:
            false_positive += 1

        elif not expected_hit and not actual_hit:
            true_negative += 1

        elif expected_hit and not actual_hit:
            false_negative += 1

    total = len(results)

    precision = (
        true_positive
        / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0
    )

    recall = (
        true_positive
        / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0
    )

    accuracy = (
        (true_positive + true_negative)
        / total
        if total > 0
        else 0
    )

    false_positive_rate = (
        false_positive
        / (false_positive + true_negative)
        if false_positive + true_negative > 0
        else 0
    )

    false_negative_rate = (
        false_negative
        / (false_negative + true_positive)
        if false_negative + true_positive > 0
        else 0
    )

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate
    }


def print_cache_errors(results):

    false_negatives = [
        result
        for result in results
        if result["expected_hit"]
        and not result["actual_hit"]
    ]

    false_positives = [
        result
        for result in results
        if not result["expected_hit"]
        and result["actual_hit"]
    ]

    if false_negatives:

        print()
        print("False Negatives")
        print("===============")

        for result in false_negatives:

            print(
                f"ID {result['id']}: "
                f"{result['query']} | "
                f"similarity={result['similarity']:.4f} | "
                f"reason={result.get('reason', 'unknown')}"
            )

    if false_positives:

        print()
        print("False Positives")
        print("================")

        for result in false_positives:

            print(
                f"ID {result['id']}: "
                f"{result['query']} | "
                f"similarity={result['similarity']:.4f} | "
                f"reason={result.get('reason', 'unknown')}"
            )


def run_baseline(questions):

    model = FakeModel(
        model_name="small",
        input_tokens=100,
        output_tokens=50,
        latency=0.20
    )

    total_latency = 0.0
    total_tokens = 0
    total_cost = 0.0

    results = []

    for item in questions:

        query = item["query"]

        start_time = time.perf_counter()

        response = model.generate(query)

        latency = (
            time.perf_counter()
            - start_time
        )

        total_latency += latency

        total_tokens += response[
            "total_tokens"
        ]

        total_cost += calculate_cost(
            input_tokens=response[
                "input_tokens"
            ],
            output_tokens=response[
                "output_tokens"
            ],
            model="small"
        )

        results.append({
            "id": item["id"],
            "query": query,
            "response": response
        })

    return {
        "total_requests": len(questions),
        "cache_hits": 0,
        "cache_misses": len(questions),
        "cache_hit_rate": 0.0,
        "average_latency": (
            total_latency / len(questions)
            if questions
            else 0
        ),
        "total_tokens": total_tokens,
        "total_cost": total_cost,
        "estimated_saved_cost": 0.0,
        "results": results
    }


def run_cost_aware_rag(questions):

    with tempfile.NamedTemporaryFile(
        suffix=".db"
    ) as temp_db:

        cache = SemanticCache(
            threshold=0.80,
            db_path=temp_db.name
        )

        retriever = Retriever(
            documents_dir="data/documents",
            chunk_size=100,
            overlap=20
        )

        retriever.build_index()

        small_model = FakeModel(
            model_name="small",
            input_tokens=100,
            output_tokens=50,
            latency=0.20
        )

        large_model = FakeModel(
            model_name="large",
            input_tokens=150,
            output_tokens=100,
            latency=0.30
        )

        router = QueryRouter(
            small_model=small_model,
            large_model=large_model
        )

        total_latency = 0.0
        total_tokens = 0
        total_cost = 0.0
        estimated_saved_cost = 0.0

        cache_hits = 0
        cache_misses = 0

        small_model_calls = 0
        large_model_calls = 0

        results = []

        for item in questions:

            query = item["query"]

            expected_hit = item.get(
                "expected_hit",
                False
            )

            start_time = time.perf_counter()

            cached_result, similarity = (
                cache.search(query)
            )

            if cached_result:

                cache_hits += 1

                saved_cost = cached_result.get(
                    "generation_cost",
                    0.0
                )

                estimated_saved_cost += (
                    saved_cost
                )

                latency = (
                    time.perf_counter()
                    - start_time
                )

                total_latency += latency

                results.append({
                    "id": item["id"],
                    "query": query,
                    "expected_hit": expected_hit,
                    "actual_hit": True,
                    "similarity": similarity,
                    "latency": latency,
                    "model_type": None,
                    "tokens": 0,
                    "cost": 0.0,
                    "saved_cost": saved_cost,
                    "reason": cache.last_search_info.get(
                        "reason",
                        "cache_hit"
                    )
                })

                continue

            cache_misses += 1

            routing_result = router.route(
                query
            )

            model = routing_result[
                "model"
            ]

            model_type = routing_result[
                "model_type"
            ]

            if model_type == "small":
                small_model_calls += 1
            else:
                large_model_calls += 1

            response = model.generate(
                query
            )

            request_cost = calculate_cost(
                input_tokens=response[
                    "input_tokens"
                ],
                output_tokens=response[
                    "output_tokens"
                ],
                model=model_type
            )

            total_tokens += response[
                "total_tokens"
            ]

            total_cost += request_cost

            cache.add(
                query=query,
                answer=response["answer"],
                generation_cost=request_cost
            )

            latency = (
                time.perf_counter()
                - start_time
            )

            total_latency += latency

            results.append({
                "id": item["id"],
                "query": query,
                "expected_hit": expected_hit,
                "actual_hit": False,
                "similarity": similarity,
                "latency": latency,
                "model_type": model_type,
                "complexity_score": routing_result[
                    "complexity_score"
                ],
                "tokens": response[
                    "total_tokens"
                ],
                "cost": request_cost,
                "saved_cost": 0.0,
                "reason": cache.last_search_info.get(
                    "reason",
                    "cache_miss"
                )
            })

        return {
            "total_requests": len(questions),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit_rate": (
                cache_hits
                / len(questions)
                if questions
                else 0
            ),
            "average_latency": (
                total_latency / len(questions)
                if questions
                else 0
            ),
            "total_tokens": total_tokens,
            "total_cost": total_cost,
            "estimated_saved_cost": (
                estimated_saved_cost
            ),
            "small_model_calls": small_model_calls,
            "large_model_calls": large_model_calls,
            "results": results
        }
def print_summary(
    baseline,
    cost_aware
):

    print()
    print("Baseline RAG")
    print("============")

    print(
        f"Total requests: "
        f"{baseline['total_requests']}"
    )

    print(
        f"Cache hits: "
        f"{baseline['cache_hits']}"
    )

    print(
        f"Cache misses: "
        f"{baseline['cache_misses']}"
    )

    print(
        f"Cache hit rate: "
        f"{baseline['cache_hit_rate']:.2%}"
    )

    print(
        f"Average latency: "
        f"{baseline['average_latency']:.4f} s"
    )

    print(
        f"Total tokens: "
        f"{baseline['total_tokens']}"
    )

    print(
        f"API cost: "
        f"${baseline['total_cost']:.8f}"
    )

    print(
        f"Estimated saved cost: "
        f"${baseline['estimated_saved_cost']}"
    )

    print()
    print("Cost-Aware RAG")
    print("==============")

    print(
        f"Total requests: "
        f"{cost_aware['total_requests']}"
    )

    print(
        f"Cache hits: "
        f"{cost_aware['cache_hits']}"
    )

    print(
        f"Cache misses: "
        f"{cost_aware['cache_misses']}"
    )

    print(
        f"Cache hit rate: "
        f"{cost_aware['cache_hit_rate']:.2%}"
    )

    print(
        f"Average latency: "
        f"{cost_aware['average_latency']:.4f} s"
    )

    print(
        f"Total tokens: "
        f"{cost_aware['total_tokens']}"
    )

    print(
        f"API cost: "
        f"${cost_aware['total_cost']:.8f}"
    )

    print(
        f"Estimated saved cost: "
        f"${cost_aware['estimated_saved_cost']:.8f}"
    )

    print()
    print("Routing Statistics")
    print("==================")

    print(
        f"Small model calls: "
        f"{cost_aware['small_model_calls']}"
    )

    print(
        f"Large model calls: "
        f"{cost_aware['large_model_calls']}"
    )

    metrics = calculate_cache_metrics(
        cost_aware["results"]
    )

    print()
    print("Cache Correctness")
    print("=================")

    print(
        f"True positives: "
        f"{metrics['true_positive']}"
    )

    print(
        f"False positives: "
        f"{metrics['false_positive']}"
    )

    print(
        f"True negatives: "
        f"{metrics['true_negative']}"
    )

    print(
        f"False negatives: "
        f"{metrics['false_negative']}"
    )

    print(
        f"Precision: "
        f"{metrics['precision']:.2%}"
    )

    print(
        f"Recall: "
        f"{metrics['recall']:.2%}"
    )

    print(
        f"Accuracy: "
        f"{metrics['accuracy']:.2%}"
    )

    print(
        f"False positive rate: "
        f"{metrics['false_positive_rate']:.2%}"
    )

    print(
        f"False negative rate: "
        f"{metrics['false_negative_rate']:.2%}"
    )

    print_cache_errors(
        cost_aware["results"]
    )

    baseline_cost = baseline[
        "total_cost"
    ]

    cost_aware_cost = cost_aware[
        "total_cost"
    ]

    cost_reduction = (
        1
        -
        (
            cost_aware_cost
            / baseline_cost
        )
    )

    baseline_latency = baseline[
        "average_latency"
    ]

    cost_aware_latency = cost_aware[
        "average_latency"
    ]

    latency_reduction = (
        1
        -
        (
            cost_aware_latency
            / baseline_latency
        )
    )

    tokens_avoided = (
        baseline["total_tokens"]
        -
        cost_aware["total_tokens"]
    )

    print()
    print("System Comparison")
    print("=================")

    print(
        f"Cost reduction: "
        f"{cost_reduction:.2%}"
    )

    print(
        f"Average latency reduction: "
        f"{latency_reduction:.2%}"
    )

    print(
        f"Tokens avoided: "
        f"{tokens_avoided}"
    )


def run_quality_benchmark():

    with open(
        QUALITY_QUESTIONS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        quality_questions = json.load(file)

    evaluator = QualityEvaluator()

    small_model = FakeModel(
        model_name="small",
        input_tokens=100,
        output_tokens=50,
        latency=0.20
    )

    large_model = FakeModel(
        model_name="large",
        input_tokens=150,
        output_tokens=100,
        latency=0.30
    )

    router = QueryRouter(
        small_model=small_model,
        large_model=large_model
    )

    baseline_scores = []
    cost_aware_scores = []

    baseline_simple_scores = []
    baseline_complex_scores = []

    cost_aware_simple_scores = []
    cost_aware_complex_scores = []

    baseline_cost = 0.0
    cost_aware_cost = 0.0

    small_model_calls = 0
    large_model_calls = 0

    for item in quality_questions:

        query = item["query"]

        expected_concepts = (
            item["expected_concepts"]
        )

        routing_result = router.route(
            query
        )

        baseline_response = (
            large_model.generate_quality_answer(
                query
            )
        )

        baseline_quality = evaluator.evaluate(
            answer=baseline_response["answer"],
            expected_concepts=expected_concepts
        )

        baseline_scores.append(
            baseline_quality["quality_score"]
        )

        if routing_result["complexity_score"] >= 2:

            baseline_complex_scores.append(
                baseline_quality["quality_score"]
            )

        else:

            baseline_simple_scores.append(
                baseline_quality["quality_score"]
            )

        baseline_cost += calculate_cost(
            input_tokens=baseline_response[
                "input_tokens"
            ],
            output_tokens=baseline_response[
                "output_tokens"
            ],
            model="large"
        )

        model = routing_result[
            "model"
        ]

        model_type = routing_result[
            "model_type"
        ]

        if model_type == "small":

            small_model_calls += 1

        else:

            large_model_calls += 1

        cost_aware_response = (
            model.generate_quality_answer(
                query
            )
        )

        cost_aware_quality = evaluator.evaluate(
            answer=cost_aware_response["answer"],
            expected_concepts=expected_concepts
        )

        cost_aware_scores.append(
            cost_aware_quality["quality_score"]
        )

        if routing_result["complexity_score"] >= 2:

            cost_aware_complex_scores.append(
                cost_aware_quality["quality_score"]
            )

        else:

            cost_aware_simple_scores.append(
                cost_aware_quality["quality_score"]
            )

        cost_aware_cost += calculate_cost(
            input_tokens=cost_aware_response[
                "input_tokens"
            ],
            output_tokens=cost_aware_response[
                "output_tokens"
            ],
            model=model_type
        )

    baseline_average = (
        sum(baseline_scores)
        / len(baseline_scores)
    )

    cost_aware_average = (
        sum(cost_aware_scores)
        / len(cost_aware_scores)
    )

    baseline_simple_average = (
        sum(baseline_simple_scores)
        / len(baseline_simple_scores)
        if baseline_simple_scores
        else 0.0
    )

    baseline_complex_average = (
        sum(baseline_complex_scores)
        / len(baseline_complex_scores)
        if baseline_complex_scores
        else 0.0
    )

    cost_aware_simple_average = (
        sum(cost_aware_simple_scores)
        / len(cost_aware_simple_scores)
        if cost_aware_simple_scores
        else 0.0
    )

    cost_aware_complex_average = (
        sum(cost_aware_complex_scores)
        / len(cost_aware_complex_scores)
        if cost_aware_complex_scores
        else 0.0
    )

    quality_difference = (
        cost_aware_average
        - baseline_average
    )

    cost_reduction = (
        1
        -
        (
            cost_aware_cost
            / baseline_cost
        )
    )

    print()
    print("Quality vs Cost Benchmark")
    print("=========================")

    print(
        f"Questions evaluated: "
        f"{len(quality_questions)}"
    )

    print(
        f"Baseline quality: "
        f"{baseline_average:.2%}"
    )

    print(
        f"Cost-aware quality: "
        f"{cost_aware_average:.2%}"
    )

    print(
        f"Quality difference: "
        f"{quality_difference:.2%}"
    )

    print()
    print("Quality by Query Complexity")
    print("===========================")

    print(
        f"Simple baseline quality: "
        f"{baseline_simple_average:.2%}"
    )

    print(
        f"Simple cost-aware quality: "
        f"{cost_aware_simple_average:.2%}"
    )

    print(
        f"Complex baseline quality: "
        f"{baseline_complex_average:.2%}"
    )

    print(
        f"Complex cost-aware quality: "
        f"{cost_aware_complex_average:.2%}"
    )

    print()
    print("Cost Comparison")
    print("===============")

    print(
        f"Baseline cost: "
        f"${baseline_cost:.8f}"
    )

    print(
        f"Cost-aware cost: "
        f"${cost_aware_cost:.8f}"
    )

    print(
        f"Quality benchmark cost reduction: "
        f"{cost_reduction:.2%}"
    )

    print()
    print("Quality Routing Statistics")
    print("==========================")

    print(
        f"Small model calls: "
        f"{small_model_calls}"
    )

    print(
        f"Large model calls: "
        f"{large_model_calls}"
    )


def run_benchmark():

    questions = load_questions()

    print()
    print("Cost-Aware RAG Benchmark")
    print("========================")
    print(
        f"Dataset size: "
        f"{len(questions)} questions"
    )

    baseline = run_baseline(
        questions
    )

    cost_aware = run_cost_aware_rag(
        questions
    )

    print_summary(
        baseline,
        cost_aware
    )


if __name__ == "__main__":

    run_benchmark()

    run_quality_benchmark()