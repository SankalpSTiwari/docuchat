from pydantic import BaseModel, Field
from typing import Optional


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_name: str
    text: str
    chunk_index: int
    metadata: dict = Field(default_factory=dict)


class DocumentMeta(BaseModel):
    doc_id: str
    source_name: str
    source_type: str
    num_chunks: int
    size_bytes: int = 0


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    source_name: str
    text: str
    score: float
    chunk_index: int
