# Kindle RAG — Personal Reading Notes Q&A

A RAG-based Q&A system for Kindle highlights. Upload your Kindle notes (`.docx`), then ask questions in natural language — the system retrieves the most relevant passages and generates grounded answers.

## Features

- **Hybrid retrieval**: vector search (BGE-large-zh-v1.5) + BM25 (character-level), fused with RRF, re-ranked by CrossEncoder (BGE-reranker-v2-m3)
- **Three query modes**:
  - `single` — one-shot Q&A
  - `multi` — multi-turn conversation with sliding-window / summarization memory
  - `react` — ReAct agent that autonomously selects tools (vector / BM25 / hybrid) across up to 5 reasoning steps
- **LangChain integration**: `BaseRetriever` wrapper + LCEL pipeline exposed at `/api/query/lc`
- **Streaming UI**: Vue 3 frontend with SSE real-time status updates

## Architecture

```
User query
    │
    ├─ vector_search (ChromaDB + BGE embeddings)  ─┐
    │                                               ├─ RRF fusion ─ CrossEncoder rerank ─ LLM
    └─ bm25_search (BM25Okapi, char-level tokens)  ─┘
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend API | FastAPI + uvicorn |
| Embeddings | sentence-transformers / BGE-large-zh-v1.5 |
| Reranker | BGE-reranker-v2-m3 (CrossEncoder) |
| Vector store | ChromaDB |
| Keyword search | rank-bm25 |
| LLM | DeepSeek (OpenAI-compatible API) |
| LangChain | langchain-core + langchain-openai (LCEL chain) |
| Frontend | Vue 3 + Vite |

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/your-username/kindle-rag.git
cd kindle-rag/backend
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and fill in your LLM_API_KEY
```

### 3. Ingest your Kindle highlights

Place your Kindle highlights `.docx` file in `backend/data/`, then:

```bash
cd backend
python ingest.py
```

This builds the ChromaDB vector index and BM25 index.

### 4. Start the app

Run `start.bat` (Windows), or manually:

```bash
# Terminal 1 — backend
cd backend
uvicorn main:app --port 8003

# Terminal 2 — frontend
cd frontend
npm install
npm run dev
```

Then open `http://localhost:5175`.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/query` | Main query endpoint (SSE streaming, supports single / multi / react modes) |
| POST | `/api/query/lc` | LangChain LCEL chain endpoint (JSON, single-turn) |
| POST | `/api/session/{id}/clear` | Clear conversation memory |
| GET | `/api/stats` | Index stats |
| GET | `/health` | Health check |

### Example request

```bash
curl -X POST http://localhost:8003/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "如何培养专注力？", "mode": "single"}'
```
