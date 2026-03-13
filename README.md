# DocuChat

A local RAG (Retrieval-Augmented Generation) app built with Streamlit, ChromaDB, and Claude. Upload documents or paste URLs and chat with their content.

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY
streamlit run app.py
```

Upload documents (PDF, DOCX, MD, TXT) or paste a URL, then ask questions about them.

## Features

- Upload PDF, DOCX, Markdown, and plain text files
- Ingest web pages from URLs
- Chat with your documents using Claude
- Source citations with relevance scores
- Persistent local vector database (ChromaDB)
- All embeddings computed locally (no data sent for embeddings)

## Requirements

- Python 3.10+
- Anthropic API key

See [CLAUDE.md](CLAUDE.md) for full developer documentation.
