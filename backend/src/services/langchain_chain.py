"""
LangChain LCEL chain wrapping the existing hybrid search pipeline.

Architecture:
  KindleRetriever (BaseRetriever) → wraps hybrid_search
  LCEL chain: retriever | format_docs | ChatPromptTemplate | ChatOpenAI | StrOutputParser
"""

from typing import List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from src.config import get_settings
from src.services.search import hybrid_search


# ── Custom Retriever ──────────────────────────────────────────────────────────

class KindleRetriever(BaseRetriever):
    """Wraps the project's hybrid search (BM25 + vector + RRF + CrossEncoder)
    as a LangChain BaseRetriever so it can slot into any LCEL chain."""

    top_k: int = 5

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        results = hybrid_search(query, top_k=self.top_k)
        return [
            Document(
                page_content=r.text,
                metadata={
                    "id": r.id,
                    "book": r.book,
                    "author": r.author,
                    "location": r.location,
                },
            )
            for r in results
        ]


# ── Prompt & output parser ────────────────────────────────────────────────────

_SYSTEM = """你是一个Kindle读书笔记助手。根据用户提供的编号高亮片段，尽可能详尽地回答问题。
- 每个具体观点后用 [N] 标注来源编号，例如：专注力需要刻意练习[1]，而非天赋[3]。
- 如果高亮内容不足以回答问题，如实说明，不要编造。"""

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM),
    ("human", "相关高亮片段：\n{context}\n\n问题：{question}"),
])


def _format_docs(docs: List[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        book = doc.metadata.get("book", "")
        author = doc.metadata.get("author", "")
        info = f"《{book}》" + (f" — {author}" if author else "")
        parts.append(f"[{i}] {info}\n{doc.page_content}")
    return "\n\n".join(parts)


# ── LCEL chain ────────────────────────────────────────────────────────────────

def build_chain(top_k: int = 5):
    """
    LCEL pipeline:
      {"context": retriever | format_docs, "question": passthrough}
        | prompt
        | llm
        | StrOutputParser()
    """
    settings = get_settings()
    retriever = KindleRetriever(top_k=top_k)
    llm = ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=0.4,
    )
    return (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | _PROMPT
        | llm
        | StrOutputParser()
    )


# ── Public function called by the API endpoint ────────────────────────────────

def lc_query(query: str, top_k: int = 5) -> dict:
    """Run the LangChain chain and return answer + sources."""
    # Retrieve docs once to return as sources alongside the answer
    retriever = KindleRetriever(top_k=top_k)
    docs = retriever.invoke(query)

    settings = get_settings()
    llm = ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=0.4,
    )
    chain = _PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": _format_docs(docs), "question": query})

    sources = [
        {
            "id": d.metadata["id"],
            "book": d.metadata["book"],
            "author": d.metadata.get("author", ""),
            "location": d.metadata.get("location", ""),
            "text": d.page_content,
            "chunk_index": 0,
        }
        for d in docs
    ]
    return {"answer": answer, "sources": sources, "mode": "langchain"}
