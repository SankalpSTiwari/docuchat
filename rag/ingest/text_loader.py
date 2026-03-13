from rag.ingest.base import BaseLoader


class TextLoader(BaseLoader):
    def load(self, source: str) -> str:
        with open(source, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
