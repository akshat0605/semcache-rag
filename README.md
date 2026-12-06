# CiteFlow (SemCache-RAG)

A multi-tenant PDF question-answering engine with hybrid vector + keyword retrieval and a Redis semantic cache that serves paraphrased repeat queries in milliseconds.

**Live Demo:** [https://semcache-rag.onrender.com/](https://semcache-rag.onrender.com/) | **Swagger API:** [https://semcache-rag.onrender.com/docs](https://semcache-rag.onrender.com/docs)

*(Hosted on Render's free tier. The first request after 15 minutes of inactivity takes ~30-50 seconds to cold-start.)*

<!-- Save a screenshot of the live UI at docs/demo.png, then uncomment the line below:
![CiteFlow UI](docs/demo.png)
-->

## Architecture

```mermaid
flowchart LR
    U[Browser / Mobile UI] --> API[FastAPI Backend]
    API --> RL[Redis Sliding-Window Rate Limiter]
    RL --> SC{Redis 8 Vector Semantic Cache}
    SC -->|Cosine Sim >= 0.82| HIT[Return Cached Answer]
    SC -->|Cache Miss| RET[Hybrid Retrieval]
    RET --> PG[(Neon PostgreSQL + pgvector HNSW)]
    RET --> BM25[BM25 Keyword Search]
    PG --> RRF[Reciprocal Rank Fusion]
    BM25 --> RRF
    RRF --> LLM[Gemini 3.5 Flash-Lite]
    LLM --> STORE[Store Vector + Answer in Redis]
    STORE --> RESP[Cited Answer Response]
```

## Key Engineering Features

- **Semantic Caching (Redis 8 Vector Search):** Embeds incoming questions and serves cached answers whenever a paraphrased query exceeds the cosine similarity threshold, cutting repeat latency and LLM token costs.
- **Hybrid Retrieval + RRF:** Combines dense vector search (`pgvector` with HNSW indexing) and sparse BM25 lexical search fused via Reciprocal Rank Fusion for accurate page-level citations.
- **Per-Tab Session Isolation & 24h Auto-Expiry:** Each browser tab gets an isolated alphanumeric session ID so visitors never see or search each other's PDFs. Uploaded chunks automatically purge from PostgreSQL after 24 hours.
- **Dual Embedding Architecture:** Supports local BGE embeddings in Docker (`EMBEDDING_PROVIDER=local`) and remote `gemini-embedding-001` API embeddings (`EMBEDDING_PROVIDER=gemini`) to run reliably within Render's 512 MB free-tier RAM ceiling.
- **Production API Guardrails:** Enforces a 10 MB streaming upload cap, PDF null-byte sanitization, exponential backoff on embedding batches, and IP-based sliding-window rate limiting in Redis.

## Design Trade-offs

- **Local vs. Cloud Embeddings:** Loading PyTorch and BGE locally gives zero-cost offline embeddings in Docker, but exceeds 512 MB RAM on free cloud tiers. Abstracting the embedder behind `EMBEDDING_PROVIDER` allows identical retrieval math across local and cloud deployments.
- **Hybrid Search over Vector-Only:** Pure dense embeddings struggle with exact IDs, acronyms, and financial figures. Combining `pgvector` HNSW with BM25 via RRF preserves semantic recall while catching exact keyword matches.
- **Ephemeral Tab Sessions over User Auth:** Generating an alphanumeric session token per browser tab (`sessionStorage`) prevents cross-user data leaks without forcing visitors through a login wall, while 24-hour TTL cleanup bounds Neon storage growth.

## Load Test & Performance Benchmarks

Measured with Locust against the FastAPI backend and Redis semantic cache:

| Metric | Result |
| :--- | :--- |
| Sustained Throughput (Locust) | **71.7 RPS** |
| Failure Rate Under Load | **0.0%** |
| Semantic Cache Hit Path | Direct vector lookup (0 LLM tokens used) |
| Max Upload Size | 10 MB streaming cap per PDF |
| Guest Data Retention | Auto-purged after 24 hours |

## Tech Stack

- **Backend:** Python 3.11, FastAPI, SQLAlchemy (Async), `asyncpg`, `pypdf`
- **Databases:** PostgreSQL + `pgvector` (Neon), Redis 8 Stack (Redis Cloud)
- **AI / Retrieval:** Gemini API (`gemini-3.5-flash-lite`, `gemini-embedding-001`), BGE embeddings (local mode), BM25 + RRF
- **DevOps & Testing:** Docker, Docker Compose, Render, `pytest`, Locust

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/ingest` | Parse, chunk, embed, and store a PDF (max 10 MB) |
| `POST` | `/query` | Run semantic cache lookup -> hybrid RAG -> cited LLM answer |
| `POST` | `/search` | Run raw passage retrieval (`hybrid`, `vector`, or `bm25`) |
| `GET` | `/documents` | List PDFs uploaded in the active session |
| `DELETE` | `/documents/{doc_name}` | Delete a single PDF from the active session |
| `DELETE` | `/documents` | Wipe all PDFs in the active session |
| `GET` | `/metrics` | Return query count, cache hit rate, latency, and tokens saved |
| `POST` | `/cache/clear` | Clear cached entries in Redis |
| `GET` | `/health` | Verify PostgreSQL and Redis connectivity |

## Environment Variables

| Variable | Description | Example |
| :--- | :--- | :--- |
| `DATABASE_URL` | PostgreSQL connection string (`pgvector` enabled) | `postgresql+asyncpg://...` |
| `REDIS_URL` | Redis 8 / Redis Stack connection string | `redis://default:pass@host:port` |
| `GEMINI_API_KEY` | Google AI Studio API key | `your_api_key` |
| `GEMINI_MODEL` | Gemini generation model name | `gemini-3.5-flash-lite` |
| `EMBEDDING_PROVIDER` | Embedding backend (`local` or `gemini`) | `gemini` |
| `RATE_LIMIT_REQUESTS` | Max `/query` requests per IP per minute | `20` |

## Run Locally with Docker

```bash
git clone [https://github.com/akshat0605/semcache-rag.git](https://github.com/akshat0605/semcache-rag.git)
cd semcache-rag
cp .env.example .env
# Add your GEMINI_API_KEY inside .env
docker compose up --build
```

Open `http://127.0.0.1:8000` in your browser.

## Testing & Load Benchmarking

```bash
# Run automated unit and API tests
pytest -v

# Run Locust load test against local instance
locust -f locustfile.py --host [http://127.0.0.1:8000](http://127.0.0.1:8000)
```

## Author

Built by **Akshat Agarwal** ([GitHub](https://github.com/akshat0605)).