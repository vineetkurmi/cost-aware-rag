import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://cost-aware-rag-frontend.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cache = SemanticCache(
    threshold=0.80
)

rag = RAGGenerator(
    chunk_size=10,
    overlap=2,
    similarity_threshold=0.5,
    top_k=3
)

metrics = Metrics()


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


cost_tracker = CostTracker(
    model_pricing=MODEL_PRICING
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

    start_time = time.perf_counter()

    result, similarity = cache.search(
        request.query
    )

    if result:

        saved_cost = result.get(
            "generation_cost",
            0.0
        )

        cost_tracker.record_saved_cost(
            saved_cost
        )

        latency = time.perf_counter() - start_time

        metrics.record_request(
            latency=latency,
            cache_hit=True,
            saved_cost=saved_cost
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

    try:

        rag_result = rag.generate(
            request.query
        )

        answer = rag_result["answer"]

        input_tokens = rag_result["input_tokens"]
        output_tokens = rag_result["output_tokens"]

        model = rag_result["model"]

    except Exception as e:

        raise HTTPException(
            status_code=502,
            detail=f"RAG generation failed: {str(e)}"
        )

    if model is None:
        request_cost = 0.0

    else:

        try:
            request_cost = cost_tracker.record_usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=model
            )

        except ValueError as e:

            raise HTTPException(
                status_code=500,
                detail=str(e)
            )

    cache.add(
        query=request.query,
        answer=answer,
        generation_cost=request_cost
    )

    latency = time.perf_counter() - start_time

    metrics.record_request(
        latency=latency,
        cache_hit=False,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        api_cost=request_cost,
        model_type=rag_result["model_type"],
        quality_fallback=rag_result.get(
            "quality_fallback",
            False
        )
    )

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
        ),
        "quality_fallback": rag_result.get(
            "quality_fallback",
            False
        ),
        "availability_fallback": rag_result.get(
            "availability_fallback",
            False
        )
    }


@app.get("/metrics")
def get_metrics():

    return metrics.get_metrics()


@app.get("/cost")
def get_cost():

    return cost_tracker.get_cost_metrics()