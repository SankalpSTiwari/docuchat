import pytest
from unittest.mock import patch
from rag.retriever import retrieve


MOCK_QUERY_RESULT = {
    "ids": [["chunk1", "chunk2"]],
    "documents": [["Text one", "Text two"]],
    "metadatas": [[
        {"doc_id": "doc1", "source_name": "a.txt", "chunk_index": 0},
        {"doc_id": "doc1", "source_name": "a.txt", "chunk_index": 1},
    ]],
    "distances": [[0.1, 0.8]],  # scores: 0.9, 0.2
}


def test_retrieve_filters_below_threshold(mock_settings):
    with patch("rag.retriever.query_collection", return_value=MOCK_QUERY_RESULT):
        citations = retrieve("test query")
    # score 0.9 passes (>=0.3), score 0.2 fails
    assert len(citations) == 1
    assert citations[0].score == pytest.approx(0.9)


def test_retrieve_sorted_by_score(mock_settings):
    result = {
        "ids": [["c1", "c2"]],
        "documents": [["A", "B"]],
        "metadatas": [[
            {"doc_id": "d1", "source_name": "f.txt", "chunk_index": 0},
            {"doc_id": "d1", "source_name": "f.txt", "chunk_index": 1},
        ]],
        "distances": [[0.4, 0.2]],  # scores 0.6, 0.8 — sorted desc → 0.8, 0.6
    }
    with patch("rag.retriever.query_collection", return_value=result):
        citations = retrieve("query")
    assert citations[0].score > citations[1].score
