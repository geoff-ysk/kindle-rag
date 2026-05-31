import asyncio
import json
import logging
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from src.config import get_settings
from src.models.schemas import QueryRequest, QueryResponse
from src.services.search import hybrid_search
from src.services.memory import get_memory, clear_memory
from src.services.generator import generate, generate_with_history
from src.services.react_agent import react_query
from src.services.langchain_chain import lc_query

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Kindle RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5175", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def sse_stream(req: QueryRequest) -> AsyncGenerator[str, None]:
    settings = get_settings()

    def emit(event: dict) -> str:
        return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    try:
        yield emit({"type": "status", "text": "检索相关笔记..."})
        await asyncio.sleep(0)

        if req.mode == "single":
            sources = await asyncio.to_thread(hybrid_search, req.query, req.top_k)
            yield emit({"type": "status", "text": f"找到 {len(sources)} 条相关高亮，生成回答..."})
            await asyncio.sleep(0)

            answer = await asyncio.to_thread(generate, req.query, sources)
            yield emit({
                "type": "result",
                "answer": answer,
                "sources": [s.model_dump() for s in sources],
                "mode": "single",
                "thinking": [],
            })

        elif req.mode == "multi":
            memory = get_memory(req.session_id, settings.memory_strategy)
            sources = await asyncio.to_thread(hybrid_search, req.query, req.top_k)
            yield emit({"type": "status", "text": f"找到 {len(sources)} 条相关高亮，生成回答..."})
            await asyncio.sleep(0)

            history = memory.get_context()
            answer = await asyncio.to_thread(generate_with_history, req.query, sources, history)
            memory.add("user", req.query)
            memory.add("assistant", answer)

            yield emit({
                "type": "result",
                "answer": answer,
                "sources": [s.model_dump() for s in sources],
                "mode": "multi",
                "thinking": [],
            })

        elif req.mode == "react":
            yield emit({"type": "status", "text": "ReAct Agent 推理中..."})
            await asyncio.sleep(0)

            answer, sources, thinking = await asyncio.to_thread(react_query, req.query)

            # Stream thinking steps
            for step in thinking:
                yield emit({"type": "thinking", "text": step})
                await asyncio.sleep(0.05)

            yield emit({
                "type": "result",
                "answer": answer,
                "sources": [s.model_dump() for s in sources],
                "mode": "react",
                "thinking": thinking,
            })

        yield emit({"type": "done"})

    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        yield emit({"type": "error", "message": str(e)})


@app.post("/api/query")
async def query(req: QueryRequest):
    return StreamingResponse(
        sse_stream(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.post("/api/session/{session_id}/clear")
async def clear_session(session_id: str):
    clear_memory(session_id)
    return {"ok": True}


@app.get("/api/stats")
async def stats():
    try:
        import chromadb
        settings = get_settings()
        client = chromadb.PersistentClient(path=settings.chroma_dir)
        col = client.get_collection("kindle")
        return {"total_chunks": col.count(), "status": "ready", "ready": _ready}
    except Exception as e:
        return {"total_chunks": 0, "status": f"not ready: {e}", "ready": False}


_ready = False

@app.on_event("startup")
async def startup():
    global _ready
    import asyncio
    from src.services.search import _get_embedder, _get_reranker, _get_collection, _get_bm25_data
    try:
        await asyncio.to_thread(_get_embedder)
        logging.info("Embedder loaded")
        await asyncio.to_thread(_get_collection)
        logging.info("ChromaDB collection loaded")
        await asyncio.to_thread(_get_bm25_data)
        logging.info("BM25 index loaded")
        await asyncio.to_thread(_get_reranker)
        logging.info("✓ All models ready")
    except Exception as e:
        logging.warning(f"Startup pre-warm failed (non-fatal): {e}")
    finally:
        _ready = True


@app.post("/api/query/lc")
async def query_lc(req: QueryRequest):
    """LangChain LCEL chain endpoint (single-turn, non-streaming).
    Demonstrates: BaseRetriever → ChatPromptTemplate → ChatOpenAI → StrOutputParser.
    """
    try:
        result = await asyncio.to_thread(lc_query, req.query, req.top_k)
        return result
    except Exception as e:
        logger.error(f"LangChain query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"ready": _ready, "status": "ok"}
