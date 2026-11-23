import json
import time
import tempfile
from pathlib import Path

from app.cache.semantic_cache import SemanticCache
from app.rag.retrieval import Retriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_FILE = PROJECT_ROOT / "tests/data/benchmark_questions.json"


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
    """
    Deterministic fake LLM used for benchmarking.

    It avoids real API calls while preserving the important
    properties needed for cost and cache evaluation:
    model selection, token usage, latency, and answers.
    """

    def __init__(
        self,
        model_name,
        input_tokens=100,
        output_tokens=50,
        latency=0.20
    ):
        self.model_name = model_name
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.latency = latency

    def generate(self, query):
        time.sleep(self.latency)

        return {
            "model": self.model_name,
            "answer": f"Generated answer for: {query}",
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": (
                self.input_tokens +
                self.output_tokens
            )
        }


def load_questions():
    with DATASET_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def calculate_cost(
    input_tokens,
    output_tokens,
    model
):
    if model not in MODEL_PRICING:
        raise ValueError(
            f"Pricing not configured for model: {model}"
        )

    pricing = MODEL_PRICING[model]

    input_cost = (
        input_tokens / 1_000_000
    ) * pricing["input"]

    output_cost = (
        output_tokens / 1_000_000
    ) * pricing["output"]

    return input_cost + output_cost


def classify_model(query):
    """
    Reproduce the project's basic routing idea.

    Complex questions use the large model.
    Other questions use the small model.
    """

    complex_keywords = {
        "compare",
        "analyze",
        "analysis",
        "evaluate",
        "derive",
        "prove",
        "tradeoff",
        "trade-offs",
        "advantages and disadvantages",
        "pros and cons"
    }

    query_lower = query.lower()

    if any(
        keyword in query_lower
        for keyword in complex_keywords
    ):
        return "large"

    return "small"


def run_baseline(questions):
    """
    Baseline system.

    Every query is sent to an LLM.
    No semantic cache is used.
    """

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

    total_latency = 0.0
    total_tokens = 0
    total_cost = 0.0

    results = []

    for item in questions:

        query = item["query"]

        model_type = classify_model(query)

        model = (
            large_model
            if model_type == "large"
            else small_model
        )

        start_time = time.perf_counter()

        response = model.generate(query)

        latency = (
            time.perf_counter()
            - start_time
        )

        cost = calculate_cost(
            input_tokens=response["input_tokens"],
            output_tokens=response["output_tokens"],
            model=model_type
        )

        total_latency += latency
        total_tokens += response["total_tokens"]
        total_cost += cost

        results.append({
            "id": item["id"],
            "query": query,
            "status": "llm_call",
            "model": model_type,
            "latency_seconds": round(
                latency,
                4
            ),
            "total_tokens": response[
                "total_tokens"
            ],
            "estimated_cost_usd": round(
                cost,
                8
            )
        })

    total_requests = len(questions)

    return {
        "total_requests": total_requests,
        "cache_hits": 0,
        "cache_misses": total_requests,
        "cache_hit_rate": 0.0,
        "average_latency_seconds": round(
            total_latency / total_requests,
            4
        ),
        "total_tokens": total_tokens,
        "total_api_cost_usd": round(
            total_cost,
            8
        ),
        "estimated_saved_cost_usd": 0.0,
        "results": results
    }


def run_cost_aware_rag(questions):
    """
    Cost-Aware RAG benchmark.

    Semantic cache is enabled, so semantically similar
    queries can reuse previous answers.
    """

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

    retriever = Retriever(
        chunk_size=10,
        overlap=2
    )

    retriever.build_index()

    with tempfile.TemporaryDirectory() as temp_dir:

        cache_db = (
            Path(temp_dir) /
            "benchmark_cache.db"
        )

        cache = SemanticCache(
            threshold=0.80,
            db_path=str(cache_db)
        )

        total_latency = 0.0
        total_tokens = 0
        total_cost = 0.0
        total_saved_cost = 0.0

        cache_hits = 0
        cache_misses = 0

        results = []

        for item in questions:

            query = item["query"]

            start_time = time.perf_counter()

            cached_answer, similarity = (
                cache.search(query)
            )

            if cached_answer:

                cache_hits += 1

                latency = (
                    time.perf_counter()
                    - start_time
                )

                saved_cost = cached_answer.get(
                    "generation_cost",
                    0.0
                )

                total_saved_cost += saved_cost

                results.append({
                    "id": item["id"],
                    "query": query,
                    "status": "cache_hit",
                    "model": "cache",
                    "similarity": round(
                        similarity,
                        4
                    ),
                    "latency_seconds": round(
                        latency,
                        4
                    ),
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0
                })

                total_latency += latency

                continue

            cache_misses += 1

            model_type = classify_model(query)

            model = (
                large_model
                if model_type == "large"
                else small_model
            )

            response = model.generate(query)

            request_cost = calculate_cost(
                input_tokens=response[
                    "input_tokens"
                ],
                output_tokens=response[
                    "output_tokens"
                ],
                model=model_type
            )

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
            total_tokens += response[
                "total_tokens"
            ]
            total_cost += request_cost

            results.append({
                "id": item["id"],
                "query": query,
                "status": "cache_miss",
                "model": model_type,
                "similarity": round(
                    similarity,
                    4
                ),
                "latency_seconds": round(
                    latency,
                    4
                ),
                "total_tokens": response[
                    "total_tokens"
                ],
                "estimated_cost_usd": round(
                    request_cost,
                    8
                )
            })

        total_requests = len(questions)

        return {
            "total_requests": total_requests,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit_rate": round(
                cache_hits / total_requests,
                4
            ),
            "average_latency_seconds": round(
                total_latency / total_requests,
                4
            ),
            "total_tokens": total_tokens,
            "total_api_cost_usd": round(
                total_cost,
                8
            ),
            "estimated_saved_cost_usd": round(
                total_saved_cost,
                8
            ),
            "results": results
        }


def print_summary(
    name,
    summary
):
    print()
    print(name)
    print("=" * len(name))

    print(
        f"Total requests: "
        f"{summary['total_requests']}"
    )

    print(
        f"Cache hits: "
        f"{summary['cache_hits']}"
    )

    print(
        f"Cache misses: "
        f"{summary['cache_misses']}"
    )

    print(
        f"Cache hit rate: "
        f"{summary['cache_hit_rate']:.2%}"
    )

    print(
        f"Average latency: "
        f"{summary['average_latency_seconds']} s"
    )

    print(
        f"Total tokens: "
        f"{summary['total_tokens']}"
    )

    print(
        f"API cost: "
        f"${summary['total_api_cost_usd']}"
    )

    print(
        f"Estimated saved cost: "
        f"${summary['estimated_saved_cost_usd']}"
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
        "Baseline RAG",
        baseline
    )

    print_summary(
        "Cost-Aware RAG",
        cost_aware
    )

    cost_reduction = 0.0

    if baseline["total_api_cost_usd"] > 0:
        cost_reduction = (
            1 -
            (
                cost_aware[
                    "total_api_cost_usd"
                ]
                /
                baseline[
                    "total_api_cost_usd"
                ]
            )
        )

    latency_reduction = 0.0

    if baseline[
        "average_latency_seconds"
    ] > 0:
        latency_reduction = (
            1 -
            (
                cost_aware[
                    "average_latency_seconds"
                ]
                /
                baseline[
                    "average_latency_seconds"
                ]
            )
        )

    tokens_avoided = (
        baseline["total_tokens"]
        -
        cost_aware["total_tokens"]
    )

    print()
    print("Comparison")
    print("==========")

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

    print()
    print("Per-query Cost-Aware Results")
    print("============================")

    for result in cost_aware["results"]:

        print(
            f"{result['id']}. "
            f"{result['status']} | "
            f"{result['model']} | "
            f"{result['latency_seconds']}s | "
            f"${result['estimated_cost_usd']}"
        )


if __name__ == "__main__":
    run_benchmark()