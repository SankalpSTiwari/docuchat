import pytest
import tempfile
import os


@pytest.fixture
def sample_txt_file(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Hello world. This is a test document. " * 50)
    return str(f)


@pytest.fixture
def sample_md_file(tmp_path):
    f = tmp_path / "sample.md"
    f.write_text("# Title\n\nSome markdown content.\n\n## Section\n\nMore content here. " * 20)
    return str(f)


@pytest.fixture
def mock_settings(monkeypatch):
    """Override settings for testing."""
    from rag import config
    config.get_settings.cache_clear()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", tempfile.mkdtemp())
    monkeypatch.setenv("CHUNK_SIZE", "200")
    monkeypatch.setenv("CHUNK_OVERLAP", "20")
    yield
    config.get_settings.cache_clear()
