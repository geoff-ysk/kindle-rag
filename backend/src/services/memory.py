"""
Conversation memory management (Q16, Q21).

Two strategies:
  sliding_window  — keep the last N turns, discard the rest (simple, fast)
  summarization   — compress old turns into a summary when context overflows

Context explosion (Q21): when history grows too long, the LLM's effective attention
degrades and cost spikes. Both strategies cap the token budget before calling the LLM.
"""

import logging
from openai import OpenAI
from src.config import get_settings

logger = logging.getLogger(__name__)

WINDOW_TURNS = 3        # sliding window: keep last N user+assistant pairs
SUMMARY_KEEP_TURNS = 2  # summarization: keep last N turns after compressing


class ConversationMemory:
    def __init__(self, strategy: str = "sliding_window"):
        self.strategy = strategy
        self.history: list[dict] = []   # [{"role": "user"|"assistant", "content": "..."}]
        self.summary: str = ""          # only used by summarization strategy

    def add(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if self._estimate_tokens() > get_settings().max_context_tokens:
            self._compress()

    def get_context(self) -> list[dict]:
        """Return messages to prepend to the LLM call."""
        if self.strategy == "sliding_window":
            # Keep last WINDOW_TURNS pairs (each pair = user + assistant = 2 messages)
            return self.history[-(WINDOW_TURNS * 2):]
        else:
            prefix = []
            if self.summary:
                prefix = [{"role": "system", "content": f"[对话历史摘要]\n{self.summary}"}]
            return prefix + self.history[-(SUMMARY_KEEP_TURNS * 2):]

    def clear(self):
        self.history = []
        self.summary = ""

    def _estimate_tokens(self) -> int:
        # Rough estimate: Chinese chars ≈ 1.5 tokens, English ≈ 0.25 tokens/char
        total = sum(len(m["content"]) for m in self.history)
        return total // 2

    def _compress(self):
        if self.strategy == "sliding_window":
            self.history = self.history[-(WINDOW_TURNS * 2):]
            logger.info("Memory: sliding window truncated history")
        else:
            self._summarize_old_turns()

    def _summarize_old_turns(self):
        keep = SUMMARY_KEEP_TURNS * 2
        to_compress = self.history[:-keep] if len(self.history) > keep else []
        if not to_compress:
            self.history = self.history[-keep:]
            return

        settings = get_settings()
        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in to_compress)
        try:
            resp = client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {"role": "system", "content": "请将以下对话历史压缩为简洁摘要，保留关键信息："},
                    {"role": "user", "content": history_text},
                ],
                temperature=0.3,
                max_tokens=300,
            )
            new_summary = resp.choices[0].message.content
            self.summary = (self.summary + "\n" + new_summary).strip() if self.summary else new_summary
            logger.info("Memory: compressed old turns into summary")
        except Exception as e:
            logger.warning(f"Memory summarization failed: {e}")
        finally:
            self.history = self.history[-keep:]


# ── Session store (in-memory, keyed by session_id) ────────────────────────────

_sessions: dict[str, ConversationMemory] = {}


def get_memory(session_id: str, strategy: str = None) -> ConversationMemory:
    if session_id not in _sessions:
        s = strategy or get_settings().memory_strategy
        _sessions[session_id] = ConversationMemory(strategy=s)
    return _sessions[session_id]


def clear_memory(session_id: str):
    if session_id in _sessions:
        _sessions[session_id].clear()
