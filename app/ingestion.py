import base64
import io
import re
import time
import httpx
import numpy as np
import pdfplumber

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


def _parse_retry_seconds(resp: httpx.Response, attempt: int) -> float:
    retry_after = resp.headers.get("retry-after")
    if retry_after:
        try:
            return min(float(retry_after) + 1.0, 65.0)
        except ValueError:
            pass
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", resp.text, flags=re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 1.0, 65.0)
    return min(float(15 * (attempt + 1)), 65.0)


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
    batch_size = 20
    with httpx.Client(timeout=90.0) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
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
                if resp.status_code == 429:
                    if "PerDay" in resp.text or "Daily" in resp.text:
                        raise RuntimeError(
                            "Gemini daily embedding quota reached (free tier). "
                            "Try again after reset or use a fresh API key."
                        )
                    if attempt < 3:
                        time.sleep(_parse_retry_seconds(resp, attempt))
                        continue
                if resp.status_code in (500, 503) and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(
                    f"Gemini embedding HTTP {resp.status_code}: {resp.text[:800]}"
                )

            for item in resp.json()["embeddings"]:
                vectors.append(_l2_normalize(item["values"]))

            if i + batch_size < len(texts):
                time.sleep(1.0)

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


def _merge_stream_rows(
    stream: list[tuple[int, list[str], list[str] | None]]
) -> list[tuple[int, list[str], list[str] | None]]:
    merged: list[tuple[int, list[str], list[str] | None]] = []
    for page_idx, row, header in stream:
        if not any(row):
            continue
        first = row[0].strip() if row else ""
        can_merge = False
        if merged and (not first or _is_date_continuation(first)):
            prev_words = len(" ".join(merged[-1][1]).split())
            if prev_words < 320:
                can_merge = True

        if can_merge:
            prev_page, prev_row, prev_header = merged[-1]
            width = max(len(prev_row), len(row))
            while len(prev_row) < width:
                prev_row.append("")
            for idx, val in enumerate(row):
                if val:
                    prev_row[idx] = _heal_text(f"{prev_row[idx]} {val}".strip())
            merged[-1] = (prev_page, prev_row, prev_header)
        else:
            merged.append((page_idx, list(row), header))
    return merged


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 50) -> list[str]:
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


def _flush_table_stream(
    stream: list[tuple[int, list[str], list[str] | None]],
    records: list[dict],
) -> None:
    if not stream:
        return

    buffer: list[str] = []
    buffer_words = 0
    buffer_page = stream[0][0]

    def flush_buf():
        nonlocal buffer, buffer_words
        if buffer:
            records.append({"page_num": buffer_page, "content": "\n".join(buffer)})
            buffer = []
            buffer_words = 0

    for page_idx, row, header in _merge_stream_rows(stream):
        use_header = bool(header and len(header) == len(row))
        parts = []
        for idx, cell in enumerate(row):
            if not cell:
                continue
            if use_header and header[idx]:
                parts.append(f"{header[idx]}: {cell}")
            else:
                parts.append(cell)

        row_text = " | ".join(parts).strip()
        if not row_text:
            continue

        row_words = len(row_text.split())
        if row_words > 480:
            flush_buf()
            row_prefix = f"{parts[0]} | " if parts else ""
            for sub in chunk_text(row_text, chunk_size=420, overlap=40):
                content = sub if sub.startswith(row_prefix[:20]) else f"{row_prefix}{sub}"
                records.append({"page_num": page_idx, "content": content})
            continue

        if buffer and (buffer_words + row_words) > 450:
            flush_buf()

        if not buffer:
            buffer_page = page_idx
        buffer.append(row_text)
        buffer_words += row_words

    flush_buf()
    stream.clear()


def _extract_non_table_text(
    page, table_bboxes: list[tuple[float, float, float, float]]
) -> str:
    if not table_bboxes:
        return _heal_text(page.extract_text() or "")

    def _outside_tables(obj):
        if obj.get("object_type") != "char":
            return True
        cx = (obj["x0"] + obj["x1"]) / 2
        cy = (obj["top"] + obj["bottom"]) / 2
        for x0, top, x1, bottom in table_bboxes:
            if x0 <= cx <= x1 and top <= cy <= bottom:
                return False
        return True

    return _heal_text(page.filter(_outside_tables).extract_text() or "")


def parse_and_embed_pdf(file_bytes: bytes) -> list[dict]:
    records: list[dict] = []
    active_header: list[str] | None = None
    table_stream: list[tuple[int, list[str], list[str] | None]] = []
    num_pages = 0

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        num_pages = len(pdf.pages)
        for page_idx, page in enumerate(pdf.pages, start=1):
            found_tables = page.find_tables() or []
            real_table_bboxes: list[tuple[float, float, float, float]] = []

            for tbl in found_tables:
                raw_table = tbl.extract() or []
                cleaned_rows = [
                    [_heal_text(c) for c in row]
                    for row in raw_table
                    if row and any(c and c.strip() for c in row)
                ]
                if len(cleaned_rows) < 2:
                    continue

                num_cols = max(len(r) for r in cleaned_rows)
                non_empty_cols = [
                    c for c in range(num_cols)
                    if any(c < len(r) and r[c] for r in cleaned_rows)
                ]
                # Skip 1-column slide frames or callout boxes so prose parser handles them
                if len(non_empty_cols) < 2:
                    continue

                cleaned_rows = [
                    [r[c] if c < len(r) else "" for c in non_empty_cols]
                    for r in cleaned_rows
                ]
                real_table_bboxes.append(tbl.bbox)

                if _looks_like_header(cleaned_rows[0]):
                    active_header = cleaned_rows[0]
                    data_rows = cleaned_rows[1:]
                else:
                    data_rows = cleaned_rows

                for row in data_rows:
                    table_stream.append((page_idx, row, active_header))

            non_table_text = _extract_non_table_text(page, real_table_bboxes)
            if not real_table_bboxes:
                _flush_table_stream(table_stream, records)
                for chunk in chunk_text(non_table_text):
                    records.append({"page_num": page_idx, "content": chunk})
            elif len(non_table_text.split()) >= 15:
                for chunk in chunk_text(non_table_text):
                    records.append({"page_num": page_idx, "content": chunk})

    _flush_table_stream(table_stream, records)

    total_words = sum(len(r["content"].split()) for r in records)
    if not records or (num_pages > 0 and total_words < num_pages * 15):
        ocr_records = _gemini_ocr_pdf(file_bytes)
        ocr_words = sum(len(r["content"].split()) for r in ocr_records)
        if ocr_words > total_words:
            records = ocr_records

    if not records:
        return []

    texts = [r["content"] for r in records]
    vectors = embed_documents(texts)

    for record, vec in zip(records, vectors):
        record["embedding"] = vec

    return records