import pytest
from unittest.mock import MagicMock, patch
from rag.models import ChatMessage, Citation
from rag.generator import _sanitize_history, generate


def make_citation(i=0):
    return Citation(
        chunk_id=f"c{i}", doc_id="d1", source_name="src.txt",
        text=f"content {i}", score=0.9, chunk_index=i
    )


def test_sanitize_history_enforces_alternating():
    history = [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="user", content="again"),  # duplicate role
        ChatMessage(role="assistant", content="hello"),
    ]
    result = _sanitize_history(history, max_turns=10)
    roles = [m["role"] for m in result]
    for a, b in zip(roles, roles[1:]):
        assert a != b


def test_sanitize_history_truncates(mock_settings):
    history = []
    for i in range(20):
        history.append(ChatMessage(role="user", content=f"q{i}"))
        history.append(ChatMessage(role="assistant", content=f"a{i}"))
    result = _sanitize_history(history, max_turns=3)
    assert len(result) <= 6  # 3 turns * 2


def test_generate_streams(mock_settings):
    mock_stream = MagicMock()
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=False)
    mock_stream.text_stream = iter(["Hello", " world"])

    with patch("rag.generator.anthropic.Anthropic") as MockClient:
        MockClient.return_value.messages.stream.return_value = mock_stream
        chunks = list(generate("test query", [make_citation()], []))
    assert "".join(chunks) == "Hello world"
