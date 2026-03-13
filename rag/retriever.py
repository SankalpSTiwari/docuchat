from rag.models import Citation
from rag.vector_store import query_collection
from rag.config import get_settings


def retrieve(query: str, top_k: int | None = None) -> list[Citation]:
    settings = get_settings()
    k = top_k or settings.top_k
    results = query_collection(query, k)

    citations = []
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
        score = 1.0 - distance  # cosine similarity from cosine distance
        if score >= settings.min_similarity_threshold:
            citations.append(
                Citation(
                    chunk_id=chunk_id,
                    doc_id=meta.get("doc_id", ""),
                    source_name=meta.get("source_name", ""),
                    text=text,
                    score=score,
                    chunk_index=meta.get("chunk_index", 0),
                )
            )

    citations.sort(key=lambda c: c.score, reverse=True)
    return citations
