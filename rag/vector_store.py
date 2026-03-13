import streamlit as st
import chromadb
from chromadb.config import Settings as ChromaSettings
from rag.config import get_settings
from rag.embedder import get_embedding_function
from rag.models import Chunk


COLLECTION_NAME = "rag_documents"


@st.cache_resource
def get_chroma_client() -> chromadb.PersistentClient:
    settings = get_settings()
    return chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection():
    client = get_chroma_client()
    ef = get_embedding_function()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[Chunk]) -> None:
    if not chunks:
        return
    collection = get_collection()
    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "doc_id": c.doc_id,
                "source_name": c.source_name,
                "chunk_index": c.chunk_index,
                **c.metadata,
            }
            for c in chunks
        ],
    )


def query_collection(query_text: str, top_k: int) -> dict:
    collection = get_collection()
    return collection.query(
        query_texts=[query_text],
        n_results=min(top_k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )


def delete_document(doc_id: str) -> None:
    collection = get_collection()
    collection.delete(where={"doc_id": doc_id})


def document_exists(doc_id: str) -> bool:
    collection = get_collection()
    results = collection.get(where={"doc_id": doc_id}, limit=1)
    return len(results["ids"]) > 0
