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

_MONTH_ABBR = {
    "jan": "january",
    "feb": "february",
    "mar": "march",
    "apr": "april",
    "may": "may",
    "jun": "june",
    "jul": "july",
    "aug": "august",
    "sep": "september",
    "sept": "september",
    "oct": "october",
    "nov": "november",
    "dec": "december",
}

_MONTH_PATTERN = (
    r"january|february|march|april|may|june|july|august|september|october|november|december"
)

_STOPWORDS = {
    "a", "an", "and", "are", "at", "be", "by", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "i", "in", "is", "it", "me", "my",
    "of", "on", "or", "our", "please", "tell", "that", "the", "this", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "will",
    "with", "you", "your",
}

_MONTH_ABBR_RE = re.compile(
    r"\b(" + "|".join(_MONTH_ABBR.keys()) + r")\.?\b", flags=re.IGNORECASE
)
_ORDINAL_RE = re.compile(r"\b0*(\d{1,2})\s*(?:st|nd|rd|th)\b", flags=re.IGNORECASE)
_DAY_MONTH_RE = re.compile(rf"\b0*(\d{{1,2}})\s+(?:of\s+)?({_MONTH_PATTERN})\b")
_MONTH_DAY_RE = re.compile(rf"\b({_MONTH_PATTERN})\s+0*(\d{{1,2}})\b")


def _normalize_text(text: str) -> str:
    low = text.lower()
    low = _ORDINAL_RE.sub(r"\1", low)
    low = _MONTH_ABBR_RE.sub(lambda m: _MONTH_ABBR[m.group(1).lower()], low)
    return low


def _extract_dates(text: str) -> set[tuple[str, str]]:
    norm = _normalize_text(text)
    dates: set[tuple[str, str]] = set()
    for day, month in _DAY_MONTH_RE.findall(norm):
        if 1 <= int(day) <= 31:
            dates.add((str(int(day)), month))
    for month, day in _MONTH_DAY_RE.findall(norm):
        if 1 <= int(day) <= 31:
            dates.add((str(int(day)), month))
    return dates


def _tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    norm = _normalize_text(text)
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", norm)
    if drop_stopwords:
        filtered = [t for t in tokens if t not in _STOPWORDS]
        if filtered:
            return filtered
    return tokens


async def vector_search(
    session: AsyncSession, question: str, tenant_id: str, limit: int = 20
) -> list[DocumentChunk]:
    expanded_question = _normalize_text(question)
    query_vec = await asyncio.to_thread(_encode_query, expanded_question)
    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.tenant_id == tenant_id)
        .order_by(DocumentChunk.embedding.cosine_distance(query_vec))
        .limit(limit)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


def _bm25_rank(
    chunks: list[DocumentChunk], question: str, limit: int = 20
) -> list[DocumentChunk]:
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


async def bm25_search(
    session: AsyncSession, question: str, tenant_id: str, limit: int = 20
) -> list[DocumentChunk]:
    stmt = select(DocumentChunk).where(DocumentChunk.tenant_id == tenant_id)
    result = await session.execute(stmt)
    chunks = list(result.scalars().all())
    return _bm25_rank(chunks, question, limit=limit)


def _date_match_rank(
    chunks: list[DocumentChunk], question: str, limit: int = 20
) -> list[DocumentChunk]:
    target_dates = _extract_dates(question)
    if not target_dates or not chunks:
        return []

    matches: list[tuple[DocumentChunk, int, int]] = []
    for chunk in chunks:
        chunk_dates = _extract_dates(chunk.content)
        overlap = len(target_dates & chunk_dates)
        if overlap > 0:
            # Prefer chunks with richer detail (e.g. schedule rows over 1-line cover notes)
            matches.append((chunk, overlap, len(chunk.content)))

    matches.sort(key=lambda item: (item[1], item[2]), reverse=True)
    return [chunk for chunk, _, _ in matches[:limit]]


def reciprocal_rank_fusion(
    ranked_lists: list[list[DocumentChunk]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[DocumentChunk, float]]:
    scores: dict[int, float] = {}
    chunk_map: dict[int, DocumentChunk] = {}
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    for results, weight in zip(ranked_lists, weights):
        for rank, chunk in enumerate(results, start=1):
            chunk_map[chunk.id] = chunk
            scores[chunk.id] = scores.get(chunk.id, 0.0) + weight / (k + rank)

    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(chunk_map[cid], score) for cid, score in fused]


def _rerank_sync(
    question: str, candidates: list[DocumentChunk], top_k: int
) -> list[dict]:
    if not candidates:
        return []

    expanded = _normalize_text(question)
    pairs = [(expanded, c.content) for c in candidates]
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

    stmt = select(DocumentChunk).where(DocumentChunk.tenant_id == tenant_id)
    tenant_chunks = list((await session.execute(stmt)).scalars().all())

    vec_results = await vector_search(session, question, tenant_id, limit=20)
    bm25_results = _bm25_rank(tenant_chunks, question, limit=20)
    date_results = _date_match_rank(tenant_chunks, question, limit=20)

    ranked_lists = [vec_results, bm25_results]
    weights = [1.0, 1.0]
    if date_results:
        ranked_lists.append(date_results)
        weights.append(3.0)

    fused = reciprocal_rank_fusion(ranked_lists, weights=weights)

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