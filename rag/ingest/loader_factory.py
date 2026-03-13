from rag.ingest.base import BaseLoader
from rag.ingest.pdf_loader import PDFLoader
from rag.ingest.text_loader import TextLoader
from rag.ingest.docx_loader import DocxLoader
from rag.ingest.url_loader import URLLoader

_REGISTRY: dict[str, type[BaseLoader]] = {
    "pdf": PDFLoader,
    "txt": TextLoader,
    "md": TextLoader,
    "docx": DocxLoader,
    "url": URLLoader,
}


def get_loader(source_type: str) -> BaseLoader:
    key = source_type.lower().lstrip(".")
    cls = _REGISTRY.get(key)
    if cls is None:
        raise ValueError(f"Unsupported source type: {source_type!r}")
    return cls()
