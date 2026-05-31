"""
Kindle highlights chunker.
Splits long highlights into ≤300-char chunks at sentence boundaries.
"""

import hashlib
import re
from typing import List
from src.models.schemas import Highlight


MAX_CHUNK_CHARS = 300


def _orig_highlight_id(h: Highlight) -> str:
    raw = f"{h.book}|{h.location}|{h.text[:80]}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def chunk_highlights(highlights: List[Highlight]) -> List[Highlight]:
    result = []
    for h in highlights:
        orig_id = _orig_highlight_id(h)
        if len(h.text) <= MAX_CHUNK_CHARS:
            result.append(h.model_copy(update={"highlight_id": orig_id}))
        else:
            chunks = _split_text(h.text)
            for i, chunk in enumerate(chunks):
                result.append(Highlight(
                    book=h.book,
                    author=h.author,
                    location=h.location,
                    date=h.date,
                    text=chunk,
                    chunk_index=i,
                    highlight_id=orig_id,
                ))
    return result


def _split_text(text: str) -> List[str]:
    # Split on Chinese/English sentence endings
    sentences = re.split(r'(?<=[。！？.!?])', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) <= MAX_CHUNK_CHARS:
            current += sent
        else:
            if current:
                chunks.append(current)
            # If single sentence exceeds limit, hard-split it
            if len(sent) > MAX_CHUNK_CHARS:
                for i in range(0, len(sent), MAX_CHUNK_CHARS):
                    chunks.append(sent[i:i + MAX_CHUNK_CHARS])
                current = ""
            else:
                current = sent
    if current:
        chunks.append(current)
    return chunks or [text[:MAX_CHUNK_CHARS]]
