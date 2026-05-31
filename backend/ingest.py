"""
One-time ingestion script.
Usage: python ingest.py [path/to/Kindle_Highlights.docx]

Parses the Word file, chunks highlights, embeds them into ChromaDB,
and saves a BM25 index to disk.
"""

import sys
import pickle
import logging
import re
from pathlib import Path

from docx import Document
from sentence_transformers import SentenceTransformer
import chromadb
from rank_bm25 import BM25Okapi

# Add backend/ to sys.path so src.* imports work
sys.path.insert(0, str(Path(__file__).parent))

from src.config import get_settings
from src.models.schemas import Highlight
from src.utils.chunker import chunk_highlights

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Kindle highlight Word parser ───────────────────────────────────────────────

def parse_kindle_docx(docx_path: str) -> list[Highlight]:
    """
    Tries to handle common Kindle highlight export formats.
    Supports the standard 'Kindle My Clippings' Word export and
    custom note-taking formats.
    """
    doc = Document(docx_path)
    highlights = []
    current_book = "Unknown"
    current_author = ""
    i = 0
    paragraphs = [p.text.strip() for p in doc.paragraphs]

    while i < len(paragraphs):
        para = paragraphs[i]
        if not para:
            i += 1
            continue

        # Detect book title (bold paragraph or starts a new section)
        if _is_book_heading(doc.paragraphs[i] if i < len(doc.paragraphs) else None, para):
            current_book, current_author = _parse_book_author(para)
            i += 1
            continue

        # Detect location/date line (Kindle format)
        loc_match = re.search(
            r'(位置|Location|Loc\.?)\s*[\s:]*([\d\-]+)',
            para, re.IGNORECASE
        )
        date_match = re.search(
            r'(\d{4}[年/-]\d{1,2}[月/-]\d{1,2}|[A-Z][a-z]+ \d+, \d{4})',
            para
        )

        if loc_match and i + 1 < len(paragraphs):
            location = loc_match.group(2)
            date = date_match.group(0) if date_match else ""
            # Next non-empty paragraph is the highlight text
            j = i + 1
            while j < len(paragraphs) and not paragraphs[j]:
                j += 1
            if j < len(paragraphs):
                text = paragraphs[j]
                if len(text) > 5:
                    highlights.append(Highlight(
                        book=current_book,
                        author=current_author,
                        location=location,
                        date=date,
                        text=text,
                    ))
                i = j + 1
            else:
                i += 1
        elif len(para) > 10 and not _is_metadata(para):
            # Fallback: treat any substantial paragraph as a highlight
            highlights.append(Highlight(
                book=current_book,
                author=current_author,
                text=para,
            ))
            i += 1
        else:
            i += 1

    logger.info(f"Parsed {len(highlights)} highlights from {docx_path}")
    return highlights


def _is_book_heading(para_obj, text: str) -> bool:
    if para_obj is None:
        return False
    if para_obj.style and 'Heading' in para_obj.style.name:
        return True
    # Bold paragraphs are often book titles
    runs = para_obj.runs
    if runs and all(r.bold for r in runs if r.text.strip()):
        return True
    return False


def _parse_book_author(text: str) -> tuple[str, str]:
    # "Book Title (Author Name)" or "Book Title - Author"
    m = re.match(r'^(.+?)\s*[（(]\s*(.+?)\s*[）)]\s*$', text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m = re.match(r'^(.+?)\s*[-—]\s*(.+)$', text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return text.strip(), ""


def _is_metadata(text: str) -> bool:
    import re
    # Filter location/date lines like "(Location 123)" or "(Location )"
    if re.match(r'^\s*\(Location[\s\d\-]*\)\s*$', text, re.IGNORECASE):
        return True
    keywords = ['highlight', 'note', 'bookmark', '高亮', '笔记', '书签', '添加于', 'added on']
    return any(k in text.lower() for k in keywords)


# ── Ingestion pipeline ─────────────────────────────────────────────────────────

def ingest(docx_path: str):
    settings = get_settings()

    logger.info("Step 1/4: Parsing highlights...")
    raw = parse_kindle_docx(docx_path)
    if not raw:
        logger.error("No highlights found. Check the Word file format.")
        return

    logger.info("Step 2/4: Chunking long highlights...")
    highlights = chunk_highlights(raw)
    logger.info(f"  {len(raw)} → {len(highlights)} chunks after splitting")

    logger.info("Step 3/4: Embedding into ChromaDB...")
    embedder = SentenceTransformer(settings.embedding_model)
    texts = [h.text for h in highlights]
    logger.info(f"  Encoding {len(texts)} texts with {settings.embedding_model}...")
    embeddings = embedder.encode(texts, batch_size=32, show_progress_bar=True).tolist()

    client = chromadb.PersistentClient(path=settings.chroma_dir)
    # Delete existing collection if re-ingesting
    try:
        client.delete_collection("kindle")
    except Exception:
        pass
    collection = client.create_collection(
        name="kindle",
        metadata={"hnsw:space": "cosine"},
    )
    metadatas = [{
        "book": h.book, "author": h.author, "location": h.location,
        "date": h.date, "chunk_index": h.chunk_index, "word_count": h.word_count,
        "highlight_id": h.highlight_id,
    } for h in highlights]
    ids = [f"h_{i:06d}" for i in range(len(highlights))]
    batch = 2000
    for start in range(0, len(highlights), batch):
        end = start + batch
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )
        logger.info(f"  Added {min(end, len(highlights))}/{len(highlights)}")
    logger.info(f"  Stored {len(highlights)} vectors in ChromaDB")

    logger.info("Step 4/4: Building BM25 index...")
    # Assign sequential IDs to match ChromaDB
    for i, h in enumerate(highlights):
        h.id = f"h_{i:06d}"
    # Store only highlight dicts + tokenized texts — BM25 is rebuilt at startup
    # (rebuilding is faster than deserializing the large BM25Okapi object)
    highlight_dicts = [h.model_dump() for h in highlights]
    tokenized = [list(h.text) for h in highlights]
    with open(settings.bm25_index_path, "wb") as f:
        pickle.dump({"highlights": highlight_dicts, "tokenized": tokenized}, f)
    logger.info(f"  BM25 index saved to {settings.bm25_index_path}")

    logger.info(f"✓ Ingestion complete: {len(highlights)} chunks ready for retrieval")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/Kindle_Highlights.docx"
    ingest(path)
