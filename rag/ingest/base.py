from abc import ABC, abstractmethod


class BaseLoader(ABC):
    @abstractmethod
    def load(self, source: str) -> str:
        """Load content from source and return raw text."""
        ...
