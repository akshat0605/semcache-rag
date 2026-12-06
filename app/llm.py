import asyncio
import httpx

from app.config import settings


def _build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{c['doc_name']} | Page {c['page_num']}]\n{c['content']}" for c in chunks
    )
    return (
        "Answer the user's question using ONLY the context below. "
        "Be concise, include exact numbers/rules, and cite page numbers like [Page X]. "
        "If the context does not contain the answer, say so.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\nANSWER:"
    )


async def generate_answer(question: str, chunks: list[dict]) -> tuple[str, int, str]:
    """Returns (answer_text, tokens_used, llm_mode)."""
    if not chunks:
        return ("No relevant information found in uploaded documents.", 0, "none")

    prompt = _build_prompt(question, chunks)
    estimated_tokens = max(50, len(prompt) // 4 + 80)

    if not settings.gemini_api_key:
        top = chunks[0]
        answer = (
            f"[Offline Extractive Mode — add GEMINI_API_KEY to .env for full AI synthesis]\n"
            f"From {top['doc_name']} (Page {top['page_num']}): {top['content']}"
        )
        return (answer, estimated_tokens, "extractive_fallback")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": settings.gemini_api_key,
    }
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 400},
    }

    async with httpx.AsyncClient(timeout=20.0) as client:
        for attempt in range(3):
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code == 200:
                body = resp.json()
                candidates = body.get("candidates", [])
                if not candidates:
                    return ("Gemini returned no answer for this context.", 0, settings.gemini_model)

                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(
                    p.get("text", "") for p in parts if not p.get("thought")
                ).strip()
                tokens = body.get("usageMetadata", {}).get(
                    "totalTokenCount", estimated_tokens
                )
                return (text, int(tokens), settings.gemini_model)

            if resp.status_code in (429, 500, 503) and attempt < 2:
                await asyncio.sleep(0.5 * (2**attempt))
                continue

            resp.raise_for_status()

    return ("LLM request failed after retries.", 0, "error")