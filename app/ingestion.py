import io
import httpx
import numpy as np
from pypdf import PdfReader

from app.config import settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
embedder = None

if settings.embedding_provider == "local":
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(settings.embedding_model)


def _l2_normalize(vec: list[float]) -> list[float]:
    arr = np.array(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return (arr / norm).tolist() if norm > 0 else arr.tolist()


def _gemini_embed_batch(texts: list[str], task_type: str) -> list[list[float]]:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_embedding_model}:batchEmbedContents"
    )
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": settings.gemini_api_key,
    }

    vectors: list[list[float]] = []
    with httpx.Client(timeout=30.0) as client:
        for i in range(0, len(texts), 50):
            batch = texts[i : i + 50]
            payload = {
                "requests": [
                    {
                        "model": f"models/{settings.gemini_embedding_model}",
                        "content": {"parts": [{"text": t}]},
                        "taskType": task_type,
                        "outputDimensionality": settings.embedding_dim,
                    }
                    for t in batch
                ]
            }
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            for item in resp.json()["embeddings"]:
                vectors.append(_l2_normalize(item["values"]))
    return vectors


def embed_documents(texts: list[str]) -> list[list[float]]:
    if settings.embedding_provider == "gemini":
        return _gemini_embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")
    return embedder.encode(texts, normalize_embeddings=True).tolist()


def embed_query(question: str) -> list[float]:
    if settings.embedding_provider == "gemini":
        return _gemini_embed_batch([question], task_type="RETRIEVAL_QUERY")[0]
    return embedder.encode(
        BGE_QUERY_PREFIX + question, normalize_embeddings=True
    ).tolist()


def chunk_text(text: str, chunk_size: int = 180, overlap: int = 35) -> list[str]:
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


def parse_and_embed_pdf(file_bytes: bytes) -> list[dict]:
    reader = PdfReader(io.BytesIO(file_bytes))
    records = []

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        for chunk in chunk_text(raw_text):
            records.append({"page_num": page_idx, "content": chunk})

    if not records:
        return []

    texts = [r["content"] for r in records]
    vectors = embed_documents(texts)

    for record, vec in zip(records, vectors):
        record["embedding"] = vec

    return records