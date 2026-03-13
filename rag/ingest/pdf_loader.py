from rag.ingest.base import BaseLoader


class PDFLoader(BaseLoader):
    def load(self, source: str) -> str:
        from pypdf import PdfReader

        reader = PdfReader(source)
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n\n".join(pages)
