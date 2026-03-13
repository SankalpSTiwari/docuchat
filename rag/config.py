from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = ""
    chroma_persist_dir: str = "./data/chroma_db"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    min_similarity_threshold: float = 0.3
    claude_model: str = "claude-sonnet-4-6"
    max_tokens: int = 2048
    max_history_turns: int = 10


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
