import requests
import html2text
from bs4 import BeautifulSoup
from rag.ingest.base import BaseLoader


class URLLoader(BaseLoader):
    def load(self, source: str) -> str:
        response = requests.get(source, timeout=30)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "lxml")
        # Remove script/style tags
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        converter = html2text.HTML2Text()
        converter.ignore_links = False
        converter.ignore_images = True
        converter.body_width = 0
        return converter.handle(str(soup))
