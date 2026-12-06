import asyncio
import re
from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import DocumentChunk
from app.ingestion import embed_query

reranker = None
if settings.embedding_provider == "local":
    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder(settings.reranker_model)

_encode_query = embed_query


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


async def vector_search(
    session: AsyncSession, question: str, tenant_id: str, limit: int = 20
) -> list[DocumentChunk]:
    query_vec = await asyncio.to_thread(_encode_query, question)
    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.tenant_id == tenant_id)
        .order_by(DocumentChunk.embedding.cosine_distance(query_vec))
        .limit(limit)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def bm25_search(
    session: AsyncSession, question: str, tenant_id: str, limit: int = 20
) -> list[DocumentChunk]:
    stmt = select(DocumentChunk).where(DocumentChunk.tenant_id == tenant_id)
    result = await session.execute(stmt)
    chunks = list(result.scalars().all())
    if not chunks:
        return []

    tokenized_corpus = [_tokenize(c.content) for c in chunks]
    query_tokens = _tokenize(question)
    if not query_tokens:
        return []

    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query_tokens)

    ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
    return [chunk for chunk, score in ranked[:limit] if score > 0]


def reciprocal_rank_fusion(
    ranked_lists: list[list[DocumentChunk]], k: int = 60
) -> list[tuple[DocumentChunk, float]]:
    scores: dict[int, float] = {}
    chunk_map: dict[int, DocumentChunk] = {}

    for results in ranked_lists:
        for rank, chunk in enumerate(results, start=1):
            chunk_map[chunk.id] = chunk
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)

    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(chunk_map[cid], score) for cid, score in fused]


def _rerank_sync(
    question: str, candidates: list[DocumentChunk], top_k: int
) -> list[dict]:
    if not candidates:
        return []

    pairs = [(question, c.content) for c in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidates, scores), key=lambda item: float(item[1]), reverse=True
    )[:top_k]

    return [
        {
            "id": chunk.id,
            "doc_name": chunk.doc_name,
            "page_num": chunk.page_num,
            "content": chunk.content,
            "score": round(float(score), 4),
        }
        for chunk, score in ranked
    ]


async def retrieve_chunks(
    session: AsyncSession,
    question: str,
    tenant_id: str = "default",
    top_k: int = 5,
    mode: str = "hybrid",
) -> list[dict]:
    if mode == "vector":
        chunks = await vector_search(session, question, tenant_id, limit=top_k)
        return [
            {
                "id": c.id,
                "doc_name": c.doc_name,
                "page_num": c.page_num,
                "content": c.content,
                "score": None,
            }
            for c in chunks
        ]

    if mode == "bm25":
        chunks = await bm25_search(session, question, tenant_id, limit=top_k)
        return [
            {
                "id": c.id,
                "doc_name": c.doc_name,
                "page_num": c.page_num,
                "content": c.content,
                "score": None,
            }
            for c in chunks
        ]

    vec_results = await vector_search(session, question, tenant_id, limit=20)
    bm25_results = await bm25_search(session, question, tenant_id, limit=20)
    fused = reciprocal_rank_fusion([vec_results, bm25_results])

    if reranker is None:
        return [
            {
                "id": chunk.id,
                "doc_name": chunk.doc_name,
                "page_num": chunk.page_num,
                "content": chunk.content,
                "score": round(float(score), 4),
            }
            for chunk, score in fused[:top_k]
        ]

    top_candidates = [chunk for chunk, _ in fused[:15]]
    return await asyncio.to_thread(_rerank_sync, question, top_candidates, top_k)