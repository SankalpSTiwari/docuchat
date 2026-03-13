# RAG Project v1 — Developer Guide

## Project Overview
A local Retrieval-Augmented Generation (RAG) application that allows users to upload documents (PDF,
DOCX, MD, TXT) or paste URLs and chat with their content via a Streamlit web UI. Answers are generated
by Claude (claude-sonnet-4-6) and grounded in retrieved document chunks, with source citations shown in
the UI. All processing runs locally except the LLM API call to Anthropic.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI                          │
│  ui/sidebar.py          ui/chat.py          ui/state.py │
└────────────────────────┬────────────────────────────────┘
                         │ calls only
                         ▼
┌─────────────────────────────────────────────────────────┐
│                   rag/pipeline.py                        │
│        ingest_document()    answer_query()               │
└───────┬──────────────────────────────────┬──────────────┘
        │                                  │
        ▼                                  ▼
┌──────────────┐                ┌──────────────────────┐
│ rag/ingest/  │                │   rag/retriever.py   │
│ (loaders)    │                │   rag/generator.py   │
└──────┬───────┘                └──────────┬───────────┘
       │                                   │
       ▼                                   ▼
┌──────────────┐                ┌──────────────────────┐
│ rag/chunker  │                │  rag/vector_store.py │◄─── ChromaDB (local)
└──────┬───────┘                │  rag/embedder.py     │◄─── SentenceTransformer (local)
       │                        └──────────────────────┘
       └──────────────────────────────────┘
                    rag/vector_store.add_chunks()         ──► Anthropic API
```

## Key Design Decisions

- **`pipeline.py` is the sole UI contract**: sidebar and chat modules only import from `pipeline.py`,
  keeping the UI decoupled from internal RAG components. Swap internals without touching UI code.

- **SentenceTransformerEF lives inside ChromaDB's embedding function interface**: ChromaDB calls
  the embedding function automatically on insert and query, ensuring embeddings are always consistent.

- **doc_id hashing**: `sha256(source_name + str(size_bytes))[:16]` provides idempotent ingestion —
  re-uploading the same file skips re-ingestion without a separate metadata database.

- **Session state centralization**: `ui/state.py` owns all `st.session_state` mutations. Other modules
  call helper functions rather than accessing session state directly.

## Running the App

```bash
# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# Launch
streamlit run app.py
# Opens http://localhost:8501
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(required)* | Anthropic API key |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | ChromaDB storage directory |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer model name |
| `CHUNK_SIZE` | `1000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K` | `5` | Number of chunks to retrieve |
| `MIN_SIMILARITY_THRESHOLD` | `0.3` | Minimum cosine similarity to include |
| `CLAUDE_MODEL` | `claude-sonnet-4-6` | Anthropic model ID |
| `MAX_TOKENS` | `2048` | Max tokens in response |
| `MAX_HISTORY_TURNS` | `10` | Chat turns to include in context |

## Module Responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Streamlit entry point, page config, wires UI modules |
| `rag/config.py` | Pydantic-settings singleton, reads `.env` |
| `rag/models.py` | Pydantic data models: Chunk, DocumentMeta, ChatMessage, Citation |
| `rag/ingest/base.py` | Abstract BaseLoader interface |
| `rag/ingest/pdf_loader.py` | Extracts text from PDF via pypdf |
| `rag/ingest/text_loader.py` | Reads `.txt` / `.md` files |
| `rag/ingest/docx_loader.py` | Extracts text from DOCX via python-docx |
| `rag/ingest/url_loader.py` | Fetches URL and converts HTML to text |
| `rag/ingest/loader_factory.py` | Maps source_type string → loader instance |
| `rag/chunker.py` | Splits text with RecursiveCharacterTextSplitter |
| `rag/embedder.py` | SentenceTransformerEF cached with `@st.cache_resource` |
| `rag/vector_store.py` | ChromaDB CRUD: add, query, delete, exists check |
| `rag/retriever.py` | Converts query to Citations with similarity filtering |
| `rag/generator.py` | Builds prompt, calls Claude API, streams response |
| `rag/pipeline.py` | Orchestrator: ingest_document(), answer_query(), remove_document() |
| `ui/state.py` | Session state helpers |
| `ui/sidebar.py` | File upload, URL input, document list with delete |
| `ui/chat.py` | Chat history display, input, streaming output, citations |

## Common Modification Points

- **Change LLM model**: update `CLAUDE_MODEL` in `.env`
- **Change chunk size**: update `CHUNK_SIZE` / `CHUNK_OVERLAP` in `.env` (re-ingest docs after changing)
- **Add a new document type**: create `rag/ingest/xyz_loader.py` implementing `BaseLoader`, register in `loader_factory.py`
- **Change embedding model**: update `EMBEDDING_MODEL` in `.env` (re-ingest all docs — old embeddings will be incompatible)

## Testing

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run all tests with coverage
pytest tests/ -v --cov=rag

# Target: ≥70% coverage on rag/
```

## Known Gotchas

1. **ChromaDB distance vs. similarity**: ChromaDB with `hnsw:space=cosine` returns *distances* (0=identical, 2=opposite). Score is computed as `1 - distance`. Distances > 1 can technically occur; scores may be negative for very dissimilar vectors.

2. **Model download on first run**: SentenceTransformer will download the embedding model (~90 MB) on the first run. This is expected and cached locally in `~/.cache/huggingface/`.

3. **Streamlit re-runs**: Streamlit re-runs the entire script on every interaction. `@st.cache_resource` on the ChromaDB client and embedding function prevents expensive re-initialization.

4. **Scanned PDF warning**: `pypdf` extracts text from text-based PDFs only. Scanned PDFs (image-based) will return empty text. Use OCR preprocessing for scanned documents.

5. **python-docx limitations**: Only extracts paragraph text. Tables, headers/footers, and text boxes may not be captured.

## Files Never to Commit

- `.env` — contains your API key
- `data/chroma_db/` — local vector database (can be large)
- `uploads/` — temporary uploaded files
