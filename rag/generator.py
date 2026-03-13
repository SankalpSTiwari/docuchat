from typing import Generator
import anthropic
from rag.models import ChatMessage, Citation
from rag.config import get_settings


SYSTEM_TEMPLATE = """You are a helpful assistant that answers questions based on the provided context.
Answer ONLY using the context below. If the context does not contain enough information to answer,
say so clearly. Do not make up information.

## Context
{context}
"""


def _build_context(citations: list[Citation]) -> str:
    parts = []
    for i, c in enumerate(citations, 1):
        parts.append(f"[{i}] Source: {c.source_name} (chunk {c.chunk_index})\n{c.text}")
    return "\n\n---\n\n".join(parts)


def _sanitize_history(history: list[ChatMessage], max_turns: int) -> list[dict]:
    """Return last max_turns pairs, enforcing alternating user/assistant roles."""
    messages = [m for m in history if m.role in ("user", "assistant")]
    # Keep last max_turns*2 messages (pairs)
    messages = messages[-(max_turns * 2):]

    # Ensure first message is user
    while messages and messages[0].role != "user":
        messages = messages[1:]

    result = []
    expected = "user"
    for m in messages:
        if m.role == expected:
            result.append({"role": m.role, "content": m.content})
            expected = "assistant" if expected == "user" else "user"
    return result


def generate(
    query: str,
    citations: list[Citation],
    history: list[ChatMessage],
) -> Generator[str, None, None]:
    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    context = _build_context(citations)
    system_prompt = SYSTEM_TEMPLATE.format(context=context)

    messages = _sanitize_history(history, settings.max_history_turns)
    messages.append({"role": "user", "content": query})

    with client.messages.stream(
        model=settings.claude_model,
        max_tokens=settings.max_tokens,
        system=system_prompt,
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text
