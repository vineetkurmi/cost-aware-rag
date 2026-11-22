import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.cache.semantic_cache import SemanticCache
from app.rag.generation import RAGGenerator
from app.monitoring.metrics import Metrics
from app.monitoring.cost import CostTracker


app = FastAPI(
    title="Cost-Aware RAG",
    description="Semantic caching and cost-aware AI routing system",
    version="1.0.0"
)


# Initialize the semantic cache
cache = SemanticCache(
    threshold=0.80
)

# Initialize the RAG pipeline
rag = RAGGenerator(
    chunk_size=10,
    overlap=2,
    similarity_threshold=0.5,
    top_k=3
)

# Initialize request metrics
metrics = Metrics()


# Define pricing for supported LLM models
MODEL_PRICING = {
    "gemini-3.5-flash-lite": {
        "input": 0.30,
        "output": 2.50
    },
    "gemini-3.6-flash": {
        "input": 0.75,
        "output": 3.75
    }
}


# Initialize the cost tracker
cost_tracker = CostTracker(
    model_pricing=MODEL_PRICING
)


class QueryRequest(BaseModel):
    query: str


@app.get("/")
def home():

    # Health check endpoint
    return {
        "message": "Cost-Aware RAG API is running"
    }


@app.post("/query")
def query(request: QueryRequest):

    # Start measuring request latency
    start_time = time.perf_counter()

    # Search the semantic cache before calling the LLM
    result, similarity = cache.search(
        request.query
    )

    # Return the cached answer if a valid cache hit is found
    if result:

        # Retrieve the cost of the original LLM generation
        saved_cost = result.get(
            "generation_cost",
            0.0
        )

        # Record the estimated cost avoided by the cache hit
        cost_tracker.record_saved_cost(
            saved_cost
        )

        # Calculate cache-hit latency
        latency = time.perf_counter() - start_time

        # Record the request as a cache hit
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
            "estimated_saved_cost_usd": round(
                saved_cost,
                8
            )
        }

    # Cache miss: generate a new answer using the RAG pipeline
    try:

        rag_result = rag.generate(
            request.query
        )

        answer = rag_result["answer"]

        input_tokens = rag_result["input_tokens"]
        output_tokens = rag_result["output_tokens"]

        # Get the actual model selected by the router
        model = rag_result["model"]

    except Exception as e:

        # Convert generation errors into an HTTP 502 response
        raise HTTPException(
            status_code=502,
            detail=f"RAG generation failed: {str(e)}"
        )

    # Calculate the generation cost using model-specific pricing
    try:

        request_cost = cost_tracker.record_usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model
        )

    except ValueError as e:

        # The model may not have pricing configured
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    # Store the generated answer and its cost in the semantic cache
    cache.add(
        query=request.query,
        answer=answer,
        generation_cost=request_cost
    )

    # Calculate total request latency
    latency = time.perf_counter() - start_time

    # Record the request as a cache miss
    metrics.record_request(
        latency=latency,
        cache_hit=False
    )

    # Return the generated response and monitoring information
    return {
        "status": "cache_miss",
        "query": request.query,
        "answer": answer,
        "model": model,
        "model_type": rag_result["model_type"],
        "complexity_score": rag_result["complexity_score"],
        "similarity": similarity,
        "cache_diagnostic": cache.last_search_info,
        "sources": rag_result["sources"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "estimated_cost_usd": round(
            request_cost,
            8
        )
    }


@app.get("/metrics")
def get_metrics():

    # Return request-level performance metrics
    return metrics.get_metrics()


@app.get("/cost")
def get_cost():

    # Return token usage and cost metrics
    return cost_tracker.get_cost_metrics()