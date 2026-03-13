import pytest
from rag.ingest.text_loader import TextLoader
from rag.ingest.loader_factory import get_loader


def test_text_loader(sample_txt_file):
    loader = TextLoader()
    text = loader.load(sample_txt_file)
    assert "Hello world" in text


def test_md_loader(sample_md_file):
    loader = get_loader("md")
    text = loader.load(sample_md_file)
    assert "Title" in text


def test_loader_factory_pdf():
    loader = get_loader("pdf")
    assert loader.__class__.__name__ == "PDFLoader"


def test_loader_factory_url():
    loader = get_loader("url")
    assert loader.__class__.__name__ == "URLLoader"


def test_loader_factory_unknown():
    with pytest.raises(ValueError, match="Unsupported source type"):
        get_loader("xyz")


def test_loader_factory_docx():
    loader = get_loader("docx")
    assert loader.__class__.__name__ == "DocxLoader"
