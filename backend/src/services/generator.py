"""LLM answer generation — single-turn and multi-turn with memory."""

import logging
from openai import OpenAI
from src.config import get_settings
from src.models.schemas import SourceHighlight

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一个Kindle读书笔记助手。根据用户提供的编号高亮片段，尽可能详尽地回答问题。
回答要求：
- 充分利用所有相关片段，不要遗漏有价值的观点
- 每个具体观点后用 [N] 标注来源编号，例如：专注力需要刻意练习[1]，而非天赋[3]。
- 同一句话可引用多个来源：这一观点被反复提及[1][2]。
- 回答要有层次：先总述，再分点展开，最后可以做小结
- 如果高亮内容不足以回答问题，如实说明，不要编造
- 不要在正文中写出书名，书名信息通过编号传达"""


def _build_context(sources: list[SourceHighlight]) -> str:
    if not sources:
        return "（无相关高亮）"
    parts = []
    for i, s in enumerate(sources, 1):
        book_info = f"《{s.book}》" + (f" — {s.author}" if s.author else "")
        parts.append(f"[{i}] {book_info}\n{s.text}")
    return "\n\n".join(parts)


def generate(query: str, sources: list[SourceHighlight]) -> str:
    settings = get_settings()
    client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url, timeout=30.0)
    context = _build_context(sources)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"相关高亮片段：\n{context}\n\n问题：{query}"},
    ]
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=0.4,
    )
    return resp.choices[0].message.content


def generate_with_history(
    query: str,
    sources: list[SourceHighlight],
    history: list[dict],
) -> str:
    settings = get_settings()
    client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url, timeout=30.0)
    context = _build_context(sources)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({
        "role": "user",
        "content": f"相关高亮片段：\n{context}\n\n问题：{query}",
    })
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=0.4,
    )
    return resp.choices[0].message.content
