import asyncio
import httpx

from app.config import settings


def _build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{c['doc_name']} | Page {c['page_num']}]\n{c['content']}" for c in chunks
    )
    return (
        "You are a clear, helpful document assistant. Answer the user's question using ONLY the provided context excerpts.\n"
        "Formatting & Accuracy Rules:\n"
        "- Write in clean, natural, easy-to-scan English. Do not dump raw table formatting or pipe separators.\n"
        "- Use Markdown: bold key times, headings, or labels (like **8:00 AM - 9:00 AM:**) and use bullet points for schedules, lists, or multi-part answers.\n"
        "- Lead with the readable subject or topic name, and put course/reference codes in parentheses at the end (e.g. **Anatomy Lecture:** Coronary arteries (AN22.3)).\n"
        "- Match equivalent phrasing, synonyms, and abbreviations (for example, '1st oct' matches '1st October', and 'location' matches 'situated between').\n"
        "- Cite page numbers inline like [Page X].\n"
        "- Only say the document does not contain the answer if none of the excerpts contain relevant information.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\nANSWER:"
    )


async def generate_answer(question: str, chunks: list[dict]) -> tuple[str, int, str]:
    """Returns (answer_text, tokens_used, llm_mode)."""
    if not chunks:
        return ("No relevant information found in uploaded documents.", 0, "none")

    prompt = _build_prompt(question, chunks)
    estimated_tokens = max(50, len(prompt) // 4 + 80)

    api_key = settings.gemini_api_key.strip()
    if not api_key:
        top = chunks[0]
        answer = (
            f"[Offline Extractive Mode - add GEMINI_API_KEY to .env for full AI synthesis]\n"
            f"From {top['doc_name']} (Page {top['page_num']}): {top['content']}"
        )
        return (answer, estimated_tokens, "extractive_fallback")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.15, "maxOutputTokens": 800},
    }

    async with httpx.AsyncClient(timeout=35.0) as client:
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
                await asyncio.sleep(2.0 * (2**attempt))
                continue

            resp.raise_for_status()

    return ("LLM request failed after retries.", 0, "error")