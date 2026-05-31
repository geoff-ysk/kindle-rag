"""
Hybrid retrieval pipeline:
  粗排1 (Coarse) : Vector search  — semantic similarity
  粗排2 (Coarse) : BM25 search    — keyword/lexical match
  融合  (Fusion) : RRF (Reciprocal Rank Fusion)
  精排  (Fine)   : Cross-encoder reranker
"""

import logging
import pickle
from functools import lru_cache
from typing import List, Tuple

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

from src.config import get_settings
from src.models.schemas import Highlight, SourceHighlight

logger = logging.getLogger(__name__)


# ── Lazy singletons (loaded once per process) ─────────────────────────────────

@lru_cache(maxsize=1)
def _get_embedder() -> SentenceTransformer:
    settings = get_settings()
    logger.info(f"Loading embedding model: {settings.embedding_model}")
    return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    settings = get_settings()
    logger.info(f"Loading reranker model: {settings.reranker_model}")
    return CrossEncoder(settings.reranker_model)


@lru_cache(maxsize=1)
def _get_collection():
    settings = get_settings()
    client = chromadb.PersistentClient(path=settings.chroma_dir)
    return client.get_collection("kindle")


@lru_cache(maxsize=1)
def _get_bm25_data():
    settings = get_settings()
    with open(settings.bm25_index_path, "rb") as f:
        data = pickle.load(f)
    # Rebuild BM25 from tokenized texts (faster than deserializing saved BM25Okapi)
    if "bm25" not in data:
        from rank_bm25 import BM25Okapi
        data["bm25"] = BM25Okapi(data["tokenized"])
    return data


# ── Stage 1: Coarse retrieval ─────────────────────────────────────────────────

def vector_search(query: str, top_k: int = 20) -> List[Tuple[str, float]]:
    """Returns [(doc_id, cosine_distance), ...] sorted by distance ascending."""
    embedder = _get_embedder()
    query_embedding = embedder.encode(query).tolist()
    collection = _get_collection()
    count = collection.count()
    if count == 0:
        return []
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
    )
    ids = results["ids"][0]
    distances = results["distances"][0]
    return list(zip(ids, distances))


def bm25_search(query: str, top_k: int = 20) -> List[Tuple[str, float]]:
    """Returns [(doc_id, bm25_score), ...] sorted by score descending."""
    data = _get_bm25_data()
    bm25 = data["bm25"]
    highlights = data["highlights"]  # list of dicts
    tokenized_query = list(query)   # character-level for Chinese
    scores = bm25.get_scores(tokenized_query)
    indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [(highlights[i]["id"], score) for i, score in indexed if score > 0]


# ── Stage 2: RRF Fusion (Q17) ─────────────────────────────────────────────────

def rrf_fusion(
    vector_results: List[Tuple[str, float]],
    bm25_results: List[Tuple[str, float]],
    k: int = 60,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> List[Tuple[str, float]]:
    """
    Reciprocal Rank Fusion.
    score(d) = Σ weight_i / (k + rank_i(d))
    k=60 is the standard smoothing constant (prevents top-ranked docs dominating).
    """
    scores: dict[str, float] = {}
    for rank, (doc_id, _) in enumerate(vector_results):
        scores[doc_id] = scores.get(doc_id, 0.0) + vector_weight / (k + rank + 1)
    for rank, (doc_id, _) in enumerate(bm25_results):
        scores[doc_id] = scores.get(doc_id, 0.0) + bm25_weight / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ── Stage 3: Rerank (Q18) ─────────────────────────────────────────────────────

def rerank(query: str, candidates: List[SourceHighlight], top_k: int = 5) -> List[SourceHighlight]:
    """
    Cross-encoder fine ranking.
    Unlike bi-encoder (vector search), cross-encoder jointly encodes (query, passage)
    giving much higher accuracy at the cost of speed — acceptable on small candidate sets.
    """
    if not candidates:
        return []
    reranker = _get_reranker()
    pairs = [(query, c.text) for c in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:top_k]]


# ── Full pipeline ─────────────────────────────────────────────────────────────

def hybrid_search(query: str, top_k: int = 5) -> List[SourceHighlight]:
    settings = get_settings()
    coarse_k = settings.coarse_top_k

    # Coarse stage
    vec_results = vector_search(query, top_k=coarse_k)
    bm25_results = bm25_search(query, top_k=coarse_k)
    logger.info(f"Coarse: vector={len(vec_results)}, bm25={len(bm25_results)}")

    # Fuse
    fused = rrf_fusion(vec_results, bm25_results)[:coarse_k]
    candidate_ids = [doc_id for doc_id, _ in fused]

    # Fetch full highlight objects
    candidates = _fetch_highlights(candidate_ids)
    logger.info(f"RRF fused: {len(candidates)} candidates → reranking")

    # Fine stage
    return rerank(query, candidates, top_k=top_k)


def _fetch_highlights(ids: List[str]) -> List[SourceHighlight]:
    if not ids:
        return []
    collection = _get_collection()
    results = collection.get(ids=ids, include=["documents", "metadatas"])

    # Group by highlight_id, preserving retrieval order
    seen: dict[str, dict] = {}
    chunk_texts: dict[str, str] = {}
    for doc_id, text, meta in zip(results["ids"], results["documents"], results["metadatas"]):
        chunk_texts[doc_id] = text
        h_id = meta.get("highlight_id") or doc_id
        if h_id not in seen:
            seen[h_id] = meta

    out = []
    for h_id, rep_meta in seen.items():
        if rep_meta.get("highlight_id"):
            # Fetch all sibling chunks and stitch back into the full original highlight
            siblings = collection.get(
                where={"highlight_id": {"$eq": h_id}},
                include=["documents", "metadatas"],
            )
            pairs = sorted(
                zip(siblings["documents"], siblings["metadatas"]),
                key=lambda x: x[1].get("chunk_index", 0),
            )
            full_text = "".join(doc for doc, _ in pairs)
        else:
            full_text = chunk_texts.get(h_id, "")

        out.append(SourceHighlight(
            id=h_id,
            text=full_text,
            book=rep_meta.get("book", ""),
            author=rep_meta.get("author", ""),
            location=rep_meta.get("location", ""),
            chunk_index=0,
        ))
    return out
