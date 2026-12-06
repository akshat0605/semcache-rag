from types import SimpleNamespace
import httpx

from app.ingestion import chunk_text
from app.retrieval import reciprocal_rank_fusion

BASE_URL = "http://127.0.0.1:8000"


def test_chunk_text_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(text, chunk_size=180, overlap=35)
    assert len(chunks) == 3
    # Verify overlap preserves boundary words between chunk 0 and chunk 1
    assert "word160" in chunks[0] and "word160" in chunks[1]


def test_rrf_ranks_consensus_chunk_first():
    c1, c2, c3 = SimpleNamespace(id=1), SimpleNamespace(id=2), SimpleNamespace(id=3)
    # Chunk 2 appears near the top of BOTH vector and BM25 lists
    vector_ranked = [c1, c2, c3]
    bm25_ranked = [c2, c3, c1]

    fused = reciprocal_rank_fusion([vector_ranked, bm25_ranked], k=60)
    assert fused[0][0].id == 2


def test_health_endpoint():
    resp = httpx.get(f"{BASE_URL}/health", timeout=5.0)
    assert resp.status_code == 200
    body = resp.json()
    assert body["database"] == "connected"
    assert body["redis"] is True


def test_paraphrase_semantic_hit_and_tenant_isolation():
    # First ask under a fresh test tenant (uses default docs or misses gracefully)
    q1 = "What is the maximum weight limit for the rover?"
    q2 = "How heavy can the rover be?"

    r1 = httpx.post(
        f"{BASE_URL}/query",
        json={"question": q1, "tenant_id": "default", "top_k": 3},
        timeout=15.0,
    )
    assert r1.status_code == 200

    r2 = httpx.post(
        f"{BASE_URL}/query",
        json={"question": q2, "tenant_id": "default", "top_k": 3},
        timeout=15.0,
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["cache_status"] == "SEMANTIC_HIT"
    assert body2["similarity_score"] >= 0.82

    # Different tenant must NOT leak "default"'s cached answer
    r3 = httpx.post(
        f"{BASE_URL}/query",
        json={"question": q1, "tenant_id": "isolated_tenant", "top_k": 3},
        timeout=15.0,
    )
    assert r3.status_code == 200
    assert r3.json()["cache_status"] == "MISS"