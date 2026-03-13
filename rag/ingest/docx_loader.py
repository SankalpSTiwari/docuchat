from rag.ingest.base import BaseLoader


class DocxLoader(BaseLoader):
    def load(self, source: str) -> str:
        from docx import Document

        doc = Document(source)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
