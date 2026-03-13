from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.models import Chunk
from rag.config import get_settings
import hashlib


def chunk_text(text: str, doc_id: str, source_name: str) -> list[Chunk]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
    )
    texts = splitter.split_text(text)
    chunks = []
    for i, t in enumerate(texts):
        chunk_id = hashlib.sha256(f"{doc_id}:{i}:{t[:50]}".encode()).hexdigest()[:16]
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                source_name=source_name,
                text=t,
                chunk_index=i,
            )
        )
    return chunks
