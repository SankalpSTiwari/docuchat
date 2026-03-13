import pytest
from unittest.mock import patch, MagicMock
from rag.models import DocumentMeta, Citation


def test_ingest_document_new(mock_settings, sample_txt_file):
    with patch("rag.pipeline.document_exists", return_value=False), \
         patch("rag.pipeline.add_chunks") as mock_add:
        from rag.pipeline import ingest_document
        doc = ingest_document(
            source=sample_txt_file,
            source_name="sample.txt",
            source_type="txt",
            size_bytes=100,
        )
    assert isinstance(doc, DocumentMeta)
    assert doc.source_name == "sample.txt"
    mock_add.assert_called_once()


def test_ingest_document_existing(mock_settings):
    with patch("rag.pipeline.document_exists", return_value=True), \
         patch("rag.pipeline.add_chunks") as mock_add:
        from rag.pipeline import ingest_document
        doc = ingest_document(
            source="/fake/path.txt",
            source_name="existing.txt",
            source_type="txt",
            size_bytes=50,
        )
    mock_add.assert_not_called()
    assert doc.num_chunks == 0  # returned without re-ingesting


def test_answer_query(mock_settings):
    mock_citations = [
        Citation(chunk_id="c1", doc_id="d1", source_name="f.txt",
                 text="relevant", score=0.9, chunk_index=0)
    ]
    mock_stream = iter(["answer text"])
    with patch("rag.pipeline.retrieve", return_value=mock_citations), \
         patch("rag.pipeline.generate", return_value=mock_stream):
        from rag.pipeline import answer_query
        stream, citations = answer_query("question", [])
    assert citations == mock_citations
    assert list(stream) == ["answer text"]


def test_remove_document(mock_settings):
    with patch("rag.pipeline.delete_document") as mock_del:
        from rag.pipeline import remove_document
        remove_document("doc123")
    mock_del.assert_called_once_with("doc123")
