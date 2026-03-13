import hashlib
import os
from rag.config import get_settings
from rag.models import DocumentMeta, ChatMessage, Citation
from rag.ingest.loader_factory import get_loader
from rag.chunker import chunk_text
from rag.vector_store import add_chunks, delete_document, document_exists
from rag.retriever import retrieve
from rag.generator import generate
from typing import Generator


def _make_doc_id(source_name: str, size: int | str) -> str:
    return hashlib.sha256(f"{source_name}{size}".encode()).hexdigest()[:16]


def ingest_document(
    source: str,
    source_name: str,
    source_type: str,
    size_bytes: int = 0,
) -> DocumentMeta:
    doc_id = _make_doc_id(source_name, size_bytes)

    if document_exists(doc_id):
        # Return existing meta without re-ingesting
        return DocumentMeta(
            doc_id=doc_id,
            source_name=source_name,
            source_type=source_type,
            num_chunks=0,
            size_bytes=size_bytes,
        )

    loader = get_loader(source_type)
    raw_text = loader.load(source)
    chunks = chunk_text(raw_text, doc_id, source_name)
    add_chunks(chunks)

    return DocumentMeta(
        doc_id=doc_id,
        source_name=source_name,
        source_type=source_type,
        num_chunks=len(chunks),
        size_bytes=size_bytes,
    )


def answer_query(
    query: str,
    history: list[ChatMessage],
) -> tuple[Generator[str, None, None], list[Citation]]:
    citations = retrieve(query)
    stream = generate(query, citations, history)
    return stream, citations


def remove_document(doc_id: str) -> None:
    delete_document(doc_id)
