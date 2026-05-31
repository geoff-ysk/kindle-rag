import hashlib
from pydantic import BaseModel, field_validator
from typing import Optional


class Highlight(BaseModel):
    id: str = ""
    book: str
    author: str = ""
    location: str = ""
    date: str = ""
    text: str
    chunk_index: int = 0
    word_count: int = 0
    highlight_id: str = ""   # shared by all chunks from the same original highlight

    def model_post_init(self, __context):
        if not self.id:
            raw = f"{self.book}|{self.location}|{self.chunk_index}|{self.text[:80]}"
            self.id = hashlib.sha256(raw.encode()).hexdigest()[:24]
        if not self.word_count:
            self.word_count = len(self.text)


class QueryRequest(BaseModel):
    query: str
    mode: str = "single"        # "single" | "multi" | "react"
    session_id: str = "default"
    top_k: int = 5


class SourceHighlight(BaseModel):
    id: str
    book: str
    author: str = ""
    location: str = ""
    text: str
    chunk_index: int = 0


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceHighlight] = []
    mode: str
    thinking: list[str] = []    # ReAct 模式下的推理步骤
