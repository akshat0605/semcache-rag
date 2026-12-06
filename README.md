# SemCache-RAG
**Live Demo:** [https://semcache-rag.onrender.com/](https://semcache-rag.onrender.com/) | **Swagger API:** [https://semcache-rag.onrender.com/docs](https://semcache-rag.onrender.com/docs)
*(Hosted on Render's free tier — first request after idle takes ~30–50s to cold-start.)*


An asynchronous, multi-tenant **Hybrid Search & Semantic Caching RAG Microservice** built with **FastAPI**, **PostgreSQL (`pgvector`)**, **Redis 8**, and **Docker**.

Instead of hitting the database and LLM API on every query, SemCache-RAG intercepts semantically similar/paraphrased prompts at a tenant-isolated Redis vector cache layer and falls back to a Hybrid Retrieval pipeline (**Dense Vector + BM25 + Reciprocal Rank Fusion + Cross-Encoder Reranking**) on cache misses.

---

## Architecture

```text
Client Request (POST /query)
        │
        ▼
┌──────────────────────┐
│  FastAPI Async API   │◄── Sliding-Window Rate Limiter (Redis ZSET)
└──────────┬───────────┘
           │ Embed Query (BAAI/bge-small-en-v1.5, 384-dim)
           ▼
┌──────────────────────┐     Similarity >= 0.82
│ Redis 8 Vector Cache │────────────────────────► Return Cached Answer (~12–108 ms)
│  (Tenant-Scoped KNN) │
└──────────┬───────────┘
           │ Cache MISS
           ▼
┌───────────────────────────────────────────┐
│        Hybrid Retrieval Pipeline          │
│  1. PostgreSQL pgvector (HNSW Top-20)     │
│  2. BM25 Lexical Search (Top-20)          │
│  3. Reciprocal Rank Fusion (RRF, k=60)    │
│  4. Cross-Encoder Rerank (MiniLM -> Top-K)│
└──────────┬────────────────────────────────┘
           ▼
┌──────────────────────┐
│  LLM Generation      │──► Write-Back to Redis (TTL) + Metrics Update
│ (Gemini / Fallback)  │
└──────────────────────┘
```

---

## Load-Test Benchmarks (`Locust`)

Tested on Ubuntu Linux against a 60+ page technical PDF corpus (`25` concurrent users, ramp rate `5/s`, `30s` sustained run, mixed original & paraphrased queries):

| Metric | Measured Result |
| :--- | :--- |
| Total Requests (`POST /query`) | **2,146** |
| Failure Rate | **0.00%** |
| Sustained Throughput | **71.70 req/s** (peak ~80 req/s) |
| Median Latency (p50) | **120 ms** |
| Tail Latency (p95) | **220 ms** |
| Avg Cache-Miss Latency (Hybrid + Rerank) | **905.15 ms** |
| Avg Cache-Hit Latency (25 concurrent users) | **108.31 ms** (**88% reduction**; **12.53 ms** solo) |

---

## Tech Stack

* **API & Async Runtime:** FastAPI, Uvicorn, Pydantic Settings, HTTPX
* **Vector & Relational Storage:** PostgreSQL 17, `pgvector` (HNSW cosine index), Async SQLAlchemy (`asyncpg`)
* **Semantic Cache & Rate Limiting:** Redis 8 (native Vector Search + `ZSET` sliding window)
* **ML / NLP Pipeline:** `BAAI/bge-small-en-v1.5`, `rank-bm25`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, Gemini API (with offline extractive fallback)
* **DevOps & Testing:** Docker, Docker Compose, Pytest, Locust

---

## Quick Start

### Option A: Run Entire Stack with Docker Compose
```bash
git clone [https://github.com/akshat0605/semcache-rag.git](https://github.com/akshat0605/semcache-rag.git)
cd semcache-rag
docker compose up --build -d
```
Open interactive Swagger docs at `http://127.0.0.1:8000/docs`.

### Option B: Local Development (Ubuntu)
```bash
docker compose up -d db redis
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt
uvicorn app.main:app --reload
```

*(Optional)* Add a Gemini API key in `.env` for full LLM synthesis (defaults to extractive fallback without a key):
```env
GEMINI_API_KEY=your_api_key_here
RATE_LIMIT_REQUESTS=20
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Verifies PostgreSQL and Redis connectivity |
| `POST` | `/ingest` | Uploads PDF, chunks with overlap, embeds, and indexes into `pgvector` |
| `POST` | `/search` | Runs `hybrid`, `vector`, or `bm25` retrieval directly |
| `POST` | `/query` | Full RAG pipeline with Redis semantic cache + rate limiting |
| `GET` | `/metrics` | Live hit rate, hit/miss average latency, and estimated tokens saved |

---

## Running Tests & Benchmarks

```bash
# Unit & integration tests (RRF ranking, chunk overlap, semantic hit, tenant isolation)
python -m pytest -v

# Headless load test
locust -f tests/locustfile.py --headless -u 25 -r 5 --run-time 30s --host [http://127.0.0.1:8000](http://127.0.0.1:8000)
```