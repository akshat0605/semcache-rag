import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Literal
import re
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, text

from app.cache import (
    check_rate_limit,
    clear_cache,
    get_metrics,
    init_cache_index,
    record_metrics,
    redis_client,
    semantic_cache_lookup,
    semantic_cache_store,
)
from app.db import AsyncSessionLocal, DocumentChunk, init_db
from app.ingestion import parse_and_embed_pdf
from app.llm import generate_answer
from app.retrieval import _encode_query, retrieve_chunks
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
RETENTION_HOURS = 24
_last_purge_ts: float = 0.0


async def ensure_created_at_column():
    table = DocumentChunk.__tablename__
    async with AsyncSessionLocal() as session:
        await session.execute(
            text(
                f"ALTER TABLE {table} "
                "ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()"
            )
        )
        await session.commit()


async def purge_expired_documents(force: bool = False) -> int:
    global _last_purge_ts
    now = time.time()
    if not force and (now - _last_purge_ts) < 1800:
        return 0
    _last_purge_ts = now

    table = DocumentChunk.__tablename__
    async with AsyncSessionLocal() as session:
        res = await session.execute(
            text(
                f"DELETE FROM {table} "
                f"WHERE created_at < NOW() - INTERVAL '{RETENTION_HOURS} hours'"
            )
        )
        await session.commit()
        return res.rowcount or 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await ensure_created_at_column()
    await purge_expired_documents(force=True)
    await init_cache_index()
    yield


app = FastAPI(title="CiteFlow", lifespan=lifespan)
STATIC_DIR = Path(__file__).parent / "static"


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=2)
    tenant_id: str = "default"
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2)
    tenant_id: str = "default"
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    async with AsyncSessionLocal() as session:
        await session.execute(text("SELECT 1"))
    redis_ok = await redis_client.ping()
    return {"status": "ok", "database": "connected", "redis": bool(redis_ok)}


@app.get("/metrics")
async def metrics():
    return await get_metrics()


@app.post("/cache/clear")
async def reset_cache():
    deleted = await clear_cache()
    return {"status": "cleared", "keys_removed": deleted}


@app.get("/documents")
async def list_documents(tenant_id: str = "default"):
    async with AsyncSessionLocal() as session:
        stmt = (
            select(
                DocumentChunk.doc_name,
                func.count(DocumentChunk.id).label("chunks"),
                func.max(DocumentChunk.page_num).label("pages"),
            )
            .where(DocumentChunk.tenant_id == tenant_id)
            .group_by(DocumentChunk.doc_name)
            .order_by(DocumentChunk.doc_name)
        )
        rows = (await session.execute(stmt)).all()

    return {
        "tenant_id": tenant_id,
        "documents": [
            {"doc_name": r.doc_name, "chunks": r.chunks, "pages": r.pages}
            for r in rows
        ],
    }


@app.delete("/documents")
async def delete_all_documents(tenant_id: str = "default"):
    async with AsyncSessionLocal() as session:
        stmt = delete(DocumentChunk).where(DocumentChunk.tenant_id == tenant_id)
        result = await session.execute(stmt)
        await session.commit()

    return {
        "status": "cleared",
        "tenant_id": tenant_id,
        "chunks_removed": result.rowcount,
    }


@app.delete("/documents/{doc_name:path}")
async def delete_document(doc_name: str, tenant_id: str = "default"):
    async with AsyncSessionLocal() as session:
        stmt = delete(DocumentChunk).where(
            DocumentChunk.tenant_id == tenant_id,
            DocumentChunk.doc_name == doc_name,
        )
        result = await session.execute(stmt)
        await session.commit()

    return {
        "status": "deleted",
        "doc_name": doc_name,
        "chunks_removed": result.rowcount,
    }


@app.post("/ingest")
async def ingest_pdf(
    file: UploadFile = File(...),
    tenant_id: str = Form("default"),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        await purge_expired_documents()
        file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="PDF exceeds the 10 MB size limit.",
            )
        records = await asyncio.to_thread(parse_and_embed_pdf, file_bytes)
        if not records:
            raise HTTPException(status_code=400, detail="No readable text found in this PDF.")

        async with AsyncSessionLocal() as session:
            await session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.tenant_id == tenant_id,
                    DocumentChunk.doc_name == file.filename,
                )
            )
            chunks = [
                DocumentChunk(
                    tenant_id=tenant_id,
                    doc_name=file.filename,
                    page_num=r["page_num"],
                    content=r["content"],
                    embedding=r["embedding"],
                )
                for r in records
            ]
            session.add_all(chunks)
            await session.commit()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"{type(exc).__name__}: {exc}"
        )

    return {
        "status": "ingested",
        "doc_name": file.filename,
        "tenant_id": tenant_id,
        "chunks_stored": len(records),
    }


@app.post("/search")
async def search_docs(payload: SearchRequest):
    start = time.perf_counter()
    async with AsyncSessionLocal() as session:
        results = await retrieve_chunks(
            session=session,
            question=payload.question,
            tenant_id=payload.tenant_id,
            top_k=payload.top_k,
            mode=payload.mode,
        )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return {
        "question": payload.question,
        "mode": payload.mode,
        "latency_ms": latency_ms,
        "results": results,
    }


_MONTH_RE = r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
_WEEKDAY_RE = r"\b(?:mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:s(?:day)?)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b"
_NEGATION_RE = r"\b(?:not|no|never|without|except|exclude|don't|doesn't|didn't|won't|can't)\b"


def _extract_guard_tokens(text: str) -> tuple[set[str], set[str], set[str], set[str]]:
    low = text.lower()
    numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", low)))
    months = {m[:3] for m in re.findall(_MONTH_RE, low)}
    weekdays = {w[:3] for w in re.findall(_WEEKDAY_RE, low)}
    negations = set(re.findall(_NEGATION_RE, low))
    return numbers, months, weekdays, negations


def _cache_entities_match(question: str, matched_question: str) -> bool:
    return _extract_guard_tokens(question) == _extract_guard_tokens(matched_question)


@app.post("/query")
async def query_rag(payload: QueryRequest, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    allowed = await check_rate_limit(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=429, detail="Rate limit exceeded. Try again in a minute."
        )

    try:
        start = time.perf_counter()
        query_vec = await asyncio.to_thread(_encode_query, payload.question)

        cached = await semantic_cache_lookup(payload.tenant_id, query_vec)
        if cached and _cache_entities_match(payload.question, cached.get("matched_question", "")):
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            await record_metrics(
                is_hit=True, latency_ms=latency_ms, tokens_saved=cached["tokens_saved"]
            )
            return {
                "question": payload.question,
                "cache_status": "SEMANTIC_HIT",
                "matched_question": cached["matched_question"],
                "similarity_score": cached["similarity_score"],
                "latency_ms": latency_ms,
                "tokens_saved": cached["tokens_saved"],
                "answer": cached["answer"],
                "citations": cached["citations"],
            }

        async with AsyncSessionLocal() as session:
            chunks = await retrieve_chunks(
                session=session,
                question=payload.question,
                tenant_id=payload.tenant_id,
                top_k=payload.top_k,
                mode="hybrid",
            )

        answer, tokens_used, llm_mode = await generate_answer(payload.question, chunks)
        citations = [
            {"doc_name": c["doc_name"], "page_num": c["page_num"], "score": c["score"]}
            for c in chunks
        ]

        low_ans = answer.lower()
        if "does not contain" not in low_ans and "no relevant information" not in low_ans:
            await semantic_cache_store(
                tenant_id=payload.tenant_id,
                question=payload.question,
                query_vec=query_vec,
                answer=answer,
                citations=citations,
                tokens_used=tokens_used,
            )

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        await record_metrics(is_hit=False, latency_ms=latency_ms)

        return {
            "question": payload.question,
            "cache_status": "MISS",
            "llm_mode": llm_mode,
            "latency_ms": latency_ms,
            "tokens_used": tokens_used,
            "answer": answer,
            "citations": citations,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"{type(exc).__name__}: {exc}"
        )