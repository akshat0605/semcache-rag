import json
import re
import time
import uuid

import numpy as np
import redis.asyncio as redis
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

try:
    from redis.commands.search.index_definition import IndexDefinition, IndexType
except ImportError:
    from redis.commands.search.indexDefinition import IndexDefinition, IndexType

from app.config import settings

INDEX_NAME = "idx:semcache"
KEY_PREFIX = "semcache:"
METRICS_KEY = "semcache:metrics"

# decode_responses=False is required so Redis stores raw float32 vector bytes safely
redis_client = redis.from_url(settings.redis_url, decode_responses=False)


def _to_str(val) -> str:
    return val.decode("utf-8") if isinstance(val, bytes) else str(val)


def _sanitize_tenant(tenant_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "", tenant_id) or "default"


async def init_cache_index():
    schema = (
        TagField("tenant_id"),
        TextField("question"),
        TextField("answer"),
        TextField("citations"),
        VectorField(
            "embedding",
            "FLAT",
            {
                "TYPE": "FLOAT32",
                "DIM": settings.embedding_dim,
                "DISTANCE_METRIC": "COSINE",
            },
        ),
    )
    definition = IndexDefinition(prefix=[KEY_PREFIX], index_type=IndexType.HASH)
    try:
        await redis_client.ft(INDEX_NAME).create_index(
            fields=schema, definition=definition
        )
    except ResponseError as exc:
        if "Index already exists" not in str(exc):
            raise


async def check_rate_limit(client_ip: str) -> bool:
    """Sliding-window log rate limiter using a Redis Sorted Set (ZSET)."""
    key = f"ratelimit:{client_ip}"
    now = time.time()
    window_start = now - settings.rate_limit_window_seconds

    pipe = redis_client.pipeline()
    pipe.zremrangebyscore(key, 0, window_start)
    pipe.zcard(key)
    _, current_count = await pipe.execute()

    if current_count >= settings.rate_limit_requests:
        return False

    pipe = redis_client.pipeline()
    pipe.zadd(key, {f"{now}-{uuid.uuid4().hex[:6]}": now})
    pipe.expire(key, settings.rate_limit_window_seconds)
    await pipe.execute()
    return True


async def semantic_cache_lookup(
    tenant_id: str, query_vec: list[float]
) -> dict | None:
    safe_tenant = _sanitize_tenant(tenant_id)
    vec_bytes = np.array(query_vec, dtype=np.float32).tobytes()

    q = (
        Query(f"(@tenant_id:{{{safe_tenant}}})=>[KNN 1 @embedding $vec AS distance]")
        .sort_by("distance")
        .return_fields("question", "answer", "citations", "tokens_used", "distance")
        .dialect(2)
    )
    res = await redis_client.ft(INDEX_NAME).search(q, query_params={"vec": vec_bytes})
    if not res.docs:
        return None

    top_doc = res.docs[0]
    similarity = 1.0 - float(top_doc.distance)
    if similarity < settings.cache_similarity_threshold:
        return None

    return {
        "matched_question": _to_str(top_doc.question),
        "answer": _to_str(top_doc.answer),
        "citations": json.loads(_to_str(top_doc.citations)),
        "tokens_saved": int(_to_str(getattr(top_doc, "tokens_used", "0"))),
        "similarity_score": round(similarity, 4),
    }


async def semantic_cache_store(
    tenant_id: str,
    question: str,
    query_vec: list[float],
    answer: str,
    citations: list[dict],
    tokens_used: int,
):
    key = f"{KEY_PREFIX}{uuid.uuid4().hex}"
    vec_bytes = np.array(query_vec, dtype=np.float32).tobytes()

    await redis_client.hset(
        key,
        mapping={
            "tenant_id": _sanitize_tenant(tenant_id),
            "question": question,
            "answer": answer,
            "citations": json.dumps(citations),
            "tokens_used": str(tokens_used),
            "embedding": vec_bytes,
        },
    )
    await redis_client.expire(key, settings.cache_ttl_seconds)


async def record_metrics(is_hit: bool, latency_ms: float, tokens_saved: int = 0):
    pipe = redis_client.pipeline()
    pipe.hincrby(METRICS_KEY, "total_queries", 1)
    if is_hit:
        pipe.hincrby(METRICS_KEY, "cache_hits", 1)
        pipe.hincrbyfloat(METRICS_KEY, "hit_latency_sum_ms", latency_ms)
        pipe.hincrby(METRICS_KEY, "tokens_saved", tokens_saved)
    else:
        pipe.hincrby(METRICS_KEY, "cache_misses", 1)
        pipe.hincrbyfloat(METRICS_KEY, "miss_latency_sum_ms", latency_ms)
    await pipe.execute()


async def get_metrics() -> dict:
    raw = await redis_client.hgetall(METRICS_KEY)
    data = {_to_str(k): float(_to_str(v)) for k, v in raw.items()}

    total = int(data.get("total_queries", 0))
    hits = int(data.get("cache_hits", 0))
    misses = int(data.get("cache_misses", 0))

    return {
        "total_queries": total,
        "cache_hits": hits,
        "cache_misses": misses,
        "cache_hit_rate_pct": round((hits / total) * 100, 2) if total else 0.0,
        "avg_hit_latency_ms": round(data.get("hit_latency_sum_ms", 0.0) / hits, 2)
        if hits
        else 0.0,
        "avg_miss_latency_ms": round(data.get("miss_latency_sum_ms", 0.0) / misses, 2)
        if misses
        else 0.0,
        "estimated_tokens_saved": int(data.get("tokens_saved", 0)),
    }

async def clear_cache() -> int:
    """Deletes cached Q&As and resets metrics while preserving the Redis vector index."""
    deleted = 0
    async for key in redis_client.scan_iter(match="semcache:*"):
        await redis_client.delete(key)
        deleted += 1
    return deleted