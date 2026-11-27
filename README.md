# Cost-Aware RAG

A cost-aware Retrieval-Augmented Generation (RAG) system that uses semantic caching, intent-aware cache validation, adaptive LLM routing, budget control, and answer-quality evaluation to reduce unnecessary LLM inference while maintaining response quality.

## Problem

LLM-powered applications can become expensive and slow when similar questions repeatedly trigger new model inference.

A traditional RAG pipeline may perform:

```text
User Query
    ↓
Retrieve Documents
    ↓
Call LLM
    ↓
Generate Answer
```

even when a semantically equivalent question has already been answered.

Cost-Aware RAG addresses this by introducing semantic caching and cost-aware routing:

```text
User Query
    ↓
Query Normalization
    ↓
Semantic Cache
    ↓
Intent + Equivalence Validation
    ├── Cache Hit ──────────────→ Return Cached Answer
    │
    └── Cache Miss
            ↓
       RAG Retrieval
            ↓
       Relevant Context?
        ├── No → Safe Closed-Domain Response
        │
        └── Yes
              ↓
       Adaptive Model Routing
        ├── Small Model
        └── Large Model
              ↓
       Answer Generation
              ↓
       Quality Evaluation
              ↓
       Cache Response
              ↓
       Return Answer
```

## Key Features

### 1. Semantic Caching

The system stores previously generated answers and compares new queries using sentence embeddings.

Instead of requiring an exact string match:

```text
"What are the advantages of machine learning?"
```

can match:

```text
"What benefits does machine learning have?"
```

A similarity score of `0.9122` was observed in the current API test, above the configured cache threshold of `0.80`.

### 2. Intent Validation

High semantic similarity alone is not sufficient.

For example:

```text
"What are the advantages of machine learning?"
```

and:

```text
"What are the disadvantages of machine learning?"
```

are closely related in topic but have opposite intent.

The cache therefore validates intent before returning a cached response.

### 3. Equivalence Validation

The system distinguishes between:

- equivalent questions
- related questions
- different intents
- opposite questions
- different concepts
- different comparison pairs

This reduces the risk of returning an incorrect cached answer merely because two questions are semantically similar.

### 4. Query Normalization

Common abbreviations and wording variations are normalized before cache matching.

Examples include:

```text
ML  → machine learning
AI  → artificial intelligence
NLP → natural language processing
API → application programming interface
```

### 5. RAG Retrieval

The system retrieves relevant chunks from the local document collection before generating an answer.

Current example knowledge base:

```text
data/documents/ml_basics.txt
```

The retrieval pipeline uses embeddings and configurable similarity thresholds.

### 6. Adaptive LLM Routing

Queries are assigned a complexity score.

Simple queries are routed to the smaller/cheaper model, while sufficiently complex queries can be routed to the larger model.

Current models:

```text
Small:
gemini-3.5-flash-lite

Large:
gemini-3.6-flash
```

### 7. Budget Control

The routing layer estimates model cost before selecting an expensive model.

If the large model exceeds the configured request budget, the system can fall back to the smaller model.

### 8. Answer Quality Evaluation

Generated answers are evaluated against retrieved context.

The quality controller uses sentence-level grounding and ignores common meta/disclaimer sentences when evaluating factual grounding.

This prevents a useful grounded answer from being incorrectly rejected because it contains a statement such as:

```text
"The provided context does not list any additional advantages."
```

### 9. Model Availability Fallback

If the large model is temporarily unavailable with a service-unavailable/503 response, the system can fall back to the smaller model.

### 10. Cost and Metrics Tracking

The API tracks:

- input tokens
- output tokens
- total tokens
- estimated API cost
- saved cache cost
- cache hits
- cache misses
- latency
- model type
- quality fallback

## Project Structure

```text
cost-aware-rag/
│
├── app/
│   ├── cache/
│   │   ├── cache_store.py
│   │   ├── equivalence_validator.py
│   │   ├── intent_validator.py
│   │   ├── query_normalizer.py
│   │   └── semantic_cache.py
│   │
│   ├── embeddings/
│   │   └── embedder.py
│   │
│   ├── llm/
│   │   ├── gemini_client.py
│   │   ├── large_model.py
│   │   └── small_model.py
│   │
│   ├── monitoring/
│   │   ├── cost.py
│   │   └── metrics.py
│   │
│   ├── rag/
│   │   ├── generation.py
│   │   ├── ingestion.py
│   │   ├── quality.py
│   │   ├── quality_evaluator.py
│   │   └── retrieval.py
│   │
│   ├── routing/
│   │   ├── budget.py
│   │   └── router.py
│   │
│   └── main.py
│
├── data/
│   └── documents/
│       └── ml_basics.txt
│
├── tests/
│   ├── benchmark.py
│   ├── data/
│   └── test_*.py
│
├── dashboard/
│   └── app.py
│
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## API

Start the FastAPI application:

```bash
source .venv/bin/activate

./.venv/bin/python3 -m uvicorn app.main:app --reload
```

The API runs at:

```text
http://127.0.0.1:8000
```

### Health Check

```http
GET /
```

Example response:

```json
{
  "message": "Cost-Aware RAG API is running"
}
```

### Query

```http
POST /query
```

Example:

```bash
curl -X POST http://127.0.0.1:8000/query \
-H "Content-Type: application/json" \
-d '{"query":"What is machine learning?"}'
```

A cache miss returns generation information such as:

```json
{
  "status": "cache_miss",
  "model_type": "small",
  "input_tokens": 69,
  "output_tokens": 51,
  "total_tokens": 120,
  "estimated_cost_usd": 0.0001482
}
```

A cache hit returns:

```json
{
  "status": "cache_hit",
  "similarity": 0.9122,
  "estimated_saved_cost_usd": 0.0001482
}
```

### Metrics

```http
GET /metrics
```

### Cost

```http
GET /cost
```

## Testing

Run the complete test suite:

```bash
./.venv/bin/python3 -m pytest tests/ -v
```

Current test status:

```text
107 passed
```

The test suite covers:

- semantic caching
- cache diagnostics
- cache TTL
- cache/RAG integration
- intent validation
- equivalence validation
- query normalization
- retrieval
- document ingestion
- model routing
- budget control
- quality evaluation
- generation
- API diagnostics
- model availability fallback

## Benchmark Results

The project includes a benchmark comparing a baseline generation pipeline with the cost-aware pipeline.

### Cache benchmark

Using the current benchmark dataset:

```text
Requests:              100
Cache hits:             17
Cache misses:           83
Cache hit rate:         17%
Tokens avoided:       2150
```

The benchmark showed:

```text
Baseline cost:       $0.01550000
Cost-aware cost:     $0.01419500
Estimated savings:   $0.00263500
Cost reduction:       8.42%
```

The cache correctness results were:

```text
Precision:   88.24%
Recall:      83.33%
Accuracy:    95.00%
False positive rate: 2.44%
False negative rate: 16.67%
```

### Quality benchmark

The quality benchmark showed:

```text
Baseline quality:      96.00%
Cost-aware quality:    96.00%
Quality difference:     0.00
```

For the benchmark dataset:

```text
Baseline cost:       $0.00731250
Cost-aware cost:     $0.00398750
Cost reduction:       45.47%
```

These benchmark figures are based on the project's controlled benchmark setup and simulated model responses. They should not be interpreted as guaranteed production savings with live Gemini traffic.

## Example Semantic Cache Flow

First request:

```text
"What are the advantages of machine learning?"
```

Result:

```text
CACHE MISS
    ↓
RAG retrieval
    ↓
Small model
    ↓
Answer generated
    ↓
Answer stored
```

Second semantically similar request:

```text
"What benefits does machine learning have?"
```

Result:

```text
CACHE HIT
    ↓
Similarity: 0.9122
    ↓
Intent: compatible
    ↓
No new LLM generation
```

This is the main cost-saving mechanism of the project.

## Technology Stack

### Backend

- Python
- FastAPI
- Pydantic

### Machine Learning / NLP

- Sentence Transformers
- NumPy
- Embeddings
- Semantic similarity

### Generative AI

- Google Gemini API
- RAG
- Adaptive model routing

### Storage

- SQLite
- Local document storage

### Testing

- pytest

### Development

- Python virtual environment
- Git
- GitHub

## Configuration

Create a `.env` file:

```env
GEMINI_API_KEY=your_api_key_here
```

Never commit the `.env` file.

The repository's `.gitignore` excludes:

```text
.env
.venv/
*.db
__pycache__/
*.backup
.DS_Store
```

## Design Principles

The project follows several important principles:

### Cost-aware by default

Prefer cheaper inference when the query does not require a larger model.

### Cache correctness over cache hit rate

A wrong cached answer is worse than a cache miss.

Therefore, semantic similarity is combined with intent/equivalence validation.

### Closed-domain safety

If relevant information cannot be retrieved from the available documents, the system does not blindly fall back to general-purpose generation.

### Quality before optimization

Caching and routing are useful only if answer quality remains acceptable.

## Limitations

The current system is a research/prototype implementation and has several limitations:

- The document collection is currently small.
- Semantic similarity thresholds may require tuning for larger datasets.
- The grounding evaluator is based on lexical/sentence-level overlap rather than a full semantic factuality evaluator.
- SQLite is suitable for local development but is not the ideal shared cache for high-concurrency production deployments.
- Benchmark results are based on a controlled benchmark and simulated responses.
- Real-world savings depend on query distribution, model pricing, cache hit rate, and workload characteristics.

## Future Improvements

Planned improvements include:

- Redis-based distributed semantic caching
- React frontend
- Production deployment
- Authentication and rate limiting
- Larger document collections
- Better semantic/factuality evaluation
- Automated threshold tuning
- More sophisticated query complexity estimation
- Multi-user cache isolation
- Observability and production dashboards
- A/B evaluation of routing strategies

## Research Question

The project is centered around:

> How can semantic caching and adaptive LLM routing reduce inference costs while maintaining answer quality?

The system provides an experimental framework for evaluating this trade-off.

## License

This project is intended for educational, research, and portfolio use.