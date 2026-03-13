import pytest
from unittest.mock import MagicMock, patch
from rag.models import Chunk


def make_chunk(i=0):
    return Chunk(
        chunk_id=f"chunk{i}",
        doc_id="doc1",
        source_name="test.txt",
        text=f"Test content number {i}",
        chunk_index=i,
    )


def test_add_chunks_calls_collection(mock_settings):
    with patch("rag.vector_store.get_collection") as mock_col:
        mock_collection = MagicMock()
        mock_col.return_value = mock_collection
        from rag.vector_store import add_chunks
        chunks = [make_chunk(0), make_chunk(1)]
        add_chunks(chunks)
        mock_collection.add.assert_called_once()


def test_add_chunks_empty(mock_settings):
    with patch("rag.vector_store.get_collection") as mock_col:
        mock_collection = MagicMock()
        mock_col.return_value = mock_collection
        from rag.vector_store import add_chunks
        add_chunks([])
        mock_collection.add.assert_not_called()


def test_delete_document(mock_settings):
    with patch("rag.vector_store.get_collection") as mock_col:
        mock_collection = MagicMock()
        mock_col.return_value = mock_collection
        from rag.vector_store import delete_document
        delete_document("doc1")
        mock_collection.delete.assert_called_once_with(where={"doc_id": "doc1"})
