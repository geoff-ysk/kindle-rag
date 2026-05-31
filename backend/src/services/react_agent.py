"""
ReAct Agent (Q22): Reasoning + Acting loop.

ReAct vs Agent Loop:
  - ReAct explicitly interleaves Thought → Action → Observation in the LLM output,
    making the reasoning trace inspectable and debuggable.
  - Pure Agent Loop just calls tools and feeds results back, without explicit
    reasoning steps in the output.

The agent can choose between three retrieval tools based on the query type.
"""

import logging
import re
from openai import OpenAI
from src.config import get_settings
from src.services.search import vector_search, bm25_search, hybrid_search, _fetch_highlights
from src.models.schemas import SourceHighlight

logger = logging.getLogger(__name__)

REACT_SYSTEM = """你是一个Kindle读书笔记检索助手，可以使用以下工具：

工具列表：
- vector_search(query): 语义向量检索，适合概念性、模糊性问题
- bm25_search(query): 关键词检索，适合精确词语匹配
- hybrid_search(query): 混合检索，适合大多数场景（推荐）

请严格按以下格式推理：
Thought: [分析问题，决定搜索策略]
Action: tool_name(query_string)
Observation: [工具返回结果]
...（建议用不同关键词多搜几次，尽可能收集全面信息）
Final Answer: [综合所有观察结果，给出详尽回答，充分利用检索到的笔记内容]

注意：
- 鼓励从不同角度搜索2-3次，覆盖话题的不同方面
- Final Answer 要详尽，不要过度简化
- 最多5步推理"""

MAX_STEPS = 5


def react_query(user_query: str) -> tuple[str, list[SourceHighlight], list[str]]:
    """
    Returns (final_answer, sources_used, thinking_steps).
    thinking_steps is the list of Thought/Action/Observation lines for display.
    """
    settings = get_settings()
    client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

    messages = [
        {"role": "system", "content": REACT_SYSTEM},
        {"role": "user", "content": user_query},
    ]

    all_sources: list[SourceHighlight] = []
    thinking_steps: list[str] = []

    for step in range(MAX_STEPS):
        resp = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0.2,
            stop=["Observation:"],   # Let us fill in the observation
        )
        text = resp.choices[0].message.content.strip()
        messages.append({"role": "assistant", "content": text})

        # Collect thinking lines
        for line in text.split("\n"):
            if line.strip():
                thinking_steps.append(line.strip())

        # Check for Final Answer
        if "Final Answer:" in text:
            answer = text.split("Final Answer:")[-1].strip()
            return answer, all_sources, thinking_steps

        # Parse Action
        action_match = re.search(r'Action:\s*(\w+)\((.+?)\)', text)
        if not action_match:
            # No action found, treat as final answer
            return text, all_sources, thinking_steps

        tool_name = action_match.group(1).strip()
        tool_input = action_match.group(2).strip().strip('"\'')

        # Execute tool
        observation, sources = _execute_tool(tool_name, tool_input, settings.final_top_k)
        all_sources.extend(sources)

        obs_text = f"Observation: {observation}"
        thinking_steps.append(obs_text)
        messages.append({"role": "user", "content": obs_text})

    return "达到最大推理步数，无法得出结论。", all_sources, thinking_steps


def _execute_tool(tool_name: str, query: str, top_k: int) -> tuple[str, list[SourceHighlight]]:
    try:
        if tool_name == "vector_search":
            results = vector_search(query, top_k=top_k)
            sources = _fetch_highlights([r[0] for r in results])
        elif tool_name == "bm25_search":
            results = bm25_search(query, top_k=top_k)
            sources = _fetch_highlights([r[0] for r in results])
        elif tool_name == "hybrid_search":
            sources = hybrid_search(query, top_k=top_k)
        else:
            return f"未知工具: {tool_name}", []

        if not sources:
            return "未找到相关高亮内容。", []

        summary_parts = []
        for i, s in enumerate(sources, 1):
            summary_parts.append(f"[{i}] 《{s.book}》\n{s.text}")
        return "找到 {} 条相关高亮：\n\n".format(len(sources)) + "\n\n".join(summary_parts), sources

    except Exception as e:
        logger.error(f"Tool {tool_name} failed: {e}")
        return f"工具执行失败: {e}", []
