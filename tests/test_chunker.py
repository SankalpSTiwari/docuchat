import pytest
from rag.chunker import chunk_text


def test_chunk_text_basic(mock_settings):
    text = "word " * 500
    chunks = chunk_text(text, "doc123", "test.txt")
    assert len(chunks) > 1
    for c in chunks:
        assert c.doc_id == "doc123"
        assert c.source_name == "test.txt"
        assert len(c.text) > 0


def test_chunk_ids_unique(mock_settings):
    text = "word " * 500
    chunks = chunk_text(text, "doc123", "test.txt")
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_short_text(mock_settings):
    text = "Short text."
    chunks = chunk_text(text, "doc1", "tiny.txt")
    assert len(chunks) == 1
    assert chunks[0].text == "Short text."
