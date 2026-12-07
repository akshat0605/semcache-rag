import io
import re
import time
import httpx
import numpy as np
import pdfplumber
import base64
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
    api_key = settings.gemini_api_key.strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_embedding_model}:batchEmbedContents"
    )
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    vectors: list[list[float]] = []
    with httpx.Client(timeout=60.0) as client:
        for i in range(0, len(texts), 25):
            batch = texts[i : i + 25]
            payload = {
                "requests": [
                    {
                        "model": f"models/{settings.gemini_embedding_model}",
                        "content": {"parts": [{"text": t[:4000]}]},
                        "taskType": task_type,
                        "outputDimensionality": settings.embedding_dim,
                    }
                    for t in batch
                ]
            }

            resp = None
            for attempt in range(4):
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 200:
                    break
                if resp.status_code in (429, 500, 503) and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(
                    f"Gemini embedding HTTP {resp.status_code}: {resp.text[:300]}"
                )

            for item in resp.json()["embeddings"]:
                vectors.append(_l2_normalize(item["values"]))

            if i + 25 < len(texts):
                time.sleep(0.25)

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


def _heal_text(text: str) -> str:
    if not text:
        return ""
    cleaned = (
        text.replace("\x00", "")
        .encode("utf-8", "ignore")
        .decode("utf-8")
    )
    # Rejoin hyphenated line breaks and wrapped month/weekday names
    cleaned = re.sub(r"-\s*\n\s*", "-", cleaned)
    cleaned = re.sub(
        r"\b(Janu|Febru|Sept|Septemb|Octo|Octob|Nov|Novemb|Dec|Decemb)\s+(ary|ember|ber|er)\b",
        r"\1\2",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(MONDA|TUESDA|WEDNES|THURSD|FRIDA|SATURD|SUNDA)\s+(DAY|AY|Y)\b",
        r"\1\2",
        cleaned,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _looks_like_header(row: list[str]) -> bool:
    if not row or not any(row):
        return False
    first = row[0].lower()
    if re.match(r"^\d{1,2}(st|nd|rd|th)?\b", first):
        return False
    joined = " ".join(row).lower()
    header_hints = ("day", "date", "time", "am", "pm", "subject", "item", "particulars", "metric")
    return any(h in joined for h in header_hints)


def _is_date_continuation(cell: str) -> bool:
    return bool(
        re.match(
            r"^(er\b|ber\b|ary\b|\d{4}\b|monday|tuesday|wednesday|thursday|friday|saturday|sunday|monda|tuesda|wednes|thursd|frida|saturd|sunda|day\b|ay\b|y\b)",
            cell.strip(),
            flags=re.IGNORECASE,
        )
    )


def _merge_continuation_rows(rows: list[list[str]]) -> list[list[str]]:
    merged: list[list[str]] = []
    for row in rows:
        if not any(row):
            continue
        first = row[0].strip() if row else ""
        if merged and (not first or _is_date_continuation(first)):
            prev = merged[-1]
            width = max(len(prev), len(row))
            while len(prev) < width:
                prev.append("")
            for idx, val in enumerate(row):
                if val:
                    prev[idx] = _heal_text(f"{prev[idx]} {val}".strip())
        else:
            merged.append(list(row))
    return merged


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

def _gemini_ocr_pdf(file_bytes: bytes) -> list[dict]:
    api_key = settings.gemini_api_key.strip()
    if not api_key:
        return []

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "application/pdf",
                            "data": base64.b64encode(file_bytes).decode("ascii"),
                        }
                    },
                    {
                        "text": (
                            "Extract all readable text from every page of this PDF accurately. "
                            "Preserve tables as clean 'Column: Value | Column: Value' rows with dates intact. "
                            "Mark the start of each page strictly as '=== PAGE N ==='."
                        )
                    },
                ]
            }
        ]
    }

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini PDF OCR HTTP {resp.status_code}: {resp.text[:300]}")

    candidates = resp.json().get("candidates") or []
    parts = (candidates[0].get("content", {}).get("parts") or []) if candidates else []
    full_text = "\n".join(p.get("text", "") for p in parts).strip()
    if not full_text:
        return []

    records: list[dict] = []
    page_blocks = re.split(r"===\s*PAGE\s+(\d+)\s*===", full_text, flags=re.IGNORECASE)

    if len(page_blocks) >= 3:
        for i in range(1, len(page_blocks), 2):
            page_num = int(page_blocks[i])
            body = _heal_text(page_blocks[i + 1])
            for chunk in chunk_text(body):
                records.append({"page_num": page_num, "content": chunk})
    else:
        for chunk in chunk_text(_heal_text(full_text)):
            records.append({"page_num": 1, "content": chunk})

    return records


def parse_and_embed_pdf(file_bytes: bytes) -> list[dict]:
    records: list[dict] = []
    active_header: list[str] | None = None

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables() or []
            page_had_table = False

            for table in tables:
                cleaned_rows = [
                    [_heal_text(c) for c in row]
                    for row in table
                    if row and any(c and c.strip() for c in row)
                ]
                if not cleaned_rows:
                    continue

                page_had_table = True

                if _looks_like_header(cleaned_rows[0]):
                    active_header = cleaned_rows[0]
                    data_rows = cleaned_rows[1:]
                elif active_header is None:
                    active_header = cleaned_rows[0]
                    data_rows = cleaned_rows[1:]
                else:
                    data_rows = cleaned_rows

                for row in _merge_continuation_rows(data_rows):
                    parts = []
                    for idx, cell in enumerate(row):
                        if not cell:
                            continue
                        col_label = (
                            active_header[idx]
                            if (active_header and idx < len(active_header) and active_header[idx])
                            else f"Column {idx + 1}"
                        )
                        parts.append(f"{col_label}: {cell}")

                    row_text = " | ".join(parts).strip()
                    if not row_text:
                        continue

                    if len(row_text.split()) <= 260:
                        records.append({"page_num": page_idx, "content": row_text})
                    else:
                        row_prefix = f"{parts[0]} | " if parts else ""
                        for sub in chunk_text(row_text, chunk_size=220, overlap=30):
                            content = sub if sub.startswith(row_prefix[:20]) else f"{row_prefix}{sub}"
                            records.append({"page_num": page_idx, "content": content})

            if not page_had_table:
                raw_text = _heal_text(page.extract_text() or "")
                for chunk in chunk_text(raw_text):
                    records.append({"page_num": page_idx, "content": chunk})

    if not records:
        records = _gemini_ocr_pdf(file_bytes)
    if not records:
        return []

    texts = [r["content"] for r in records]
    vectors = embed_documents(texts)

    for record, vec in zip(records, vectors):
        record["embedding"] = vec

    return records