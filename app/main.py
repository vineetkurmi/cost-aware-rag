import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.cache.semantic_cache import SemanticCache
from app.llm.gemini_client import GeminiClient
from app.monitoring.metrics import Metrics
from app.monitoring.cost import CostTracker


app = FastAPI(
    title="Cost-Aware RAG",
    description="Semantic caching and cost-aware AI routing system",
    version="1.0.0"
)


# Initialize components
cache = SemanticCache(threshold=0.80)
gemini = GeminiClient()
metrics = Metrics()

cost_tracker = CostTracker(
    input_price_per_million=0.30,
    output_price_per_million=2.50
)


class QueryRequest(BaseModel):
    query: str


@app.get("/")
def home():
    return {
        "message": "Cost-Aware RAG API is running"
    }


@app.post("/query")
def query(request: QueryRequest):

    # Start measuring request latency
    start_time = time.perf_counter()

    # Step 1: Search semantic cache
    result, similarity = cache.search(request.query)

    # Step 2: Cache HIT
    if result:

        # Retrieve the cost of the original generation
        saved_cost = result.get("generation_cost", 0.0)

        # Record that this cost was avoided
        cost_tracker.record_saved_cost(saved_cost)

        latency = time.perf_counter() - start_time

        metrics.record_request(
            latency=latency,
            cache_hit=True
        )

        return {
            "status": "cache_hit",
            "query": request.query,
            "matched_query": result["query"],
            "answer": result["answer"],
            "similarity": similarity,
            "cache_diagnostic": cache.last_search_info,
            "estimated_saved_cost_usd": round(saved_cost, 8)
        }

    # Step 3: Cache MISS → call Gemini
    try:

        gemini_result = gemini.generate(request.query)

        answer = gemini_result["answer"]

        input_tokens = gemini_result["input_tokens"]
        output_tokens = gemini_result["output_tokens"]

    except Exception as e:

        raise HTTPException(
            status_code=502,
            detail=f"LLM generation failed: {str(e)}"
        )

    # Step 4: Calculate API cost
    request_cost = cost_tracker.record_usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens
    )

    # Step 5: Store answer + generation cost in cache
    cache.add(
        query=request.query,
        answer=answer,
        generation_cost=request_cost
    )

    # Step 6: Record request metrics
    latency = time.perf_counter() - start_time

    metrics.record_request(
        latency=latency,
        cache_hit=False
    )

    # Step 7: Return response
    return {
        "status": "cache_miss",
        "query": request.query,
        "answer": answer,
        "similarity": similarity,
        "cache_diagnostic": cache.last_search_info,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "estimated_cost_usd": round(request_cost, 8)
    }


@app.get("/metrics")
def get_metrics():

    return metrics.get_metrics()


@app.get("/cost")
def get_cost():

    return cost_tracker.get_cost_metrics()