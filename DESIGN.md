# DESIGN.md — DocuChat RAG Project Internals & Architecture

Personal reference document. Dense and technical by design.

---

## 1. What is RAG?

**The core problem**: LLMs are frozen at training time. They don't know your PDFs, your internal docs, or anything uploaded after their cutoff. Fine-tuning is expensive and requires retraining for every update.

**RAG (Retrieval-Augmented Generation)** sidesteps this by giving the model the relevant text at query time as part of the prompt. The LLM never "learns" the documents — it just reads them on demand.

**Three phases**:

1. **Ingest** — load documents, split into chunks, embed each chunk into a vector, store in a vector DB
2. **Retrieve** — embed the user's query, find the most similar chunks by cosine similarity
3. **Generate** — inject those chunks as context into a prompt, call the LLM, stream the response

**Why it works**: LLMs are excellent at reading comprehension. Give GPT-4 or Claude a passage and ask a question about it — they nail it. RAG leverages this strength while offloading the "memory" problem to a search index that can be updated without retraining.

---

## 2. How Embeddings & Vector Search Work

### Embeddings

A text embedding model (here: `all-MiniLM-L6-v2` via SentenceTransformers) maps text → a dense float vector of fixed dimensionality (384 dims for MiniLM).

Key property: **semantically similar text produces vectors that are close in the embedding space**. "The cat sat on the mat" and "A feline rested on a rug" map to nearby points even though they share no words.

This is learned during training on massive text corpora — the model learns a geometry where meaning corresponds to distance.

### Cosine Similarity

The similarity metric used here is **cosine similarity**:

```
cosine_sim(A, B) = (A · B) / (|A| × |B|)
```

This measures the **angle** between two vectors, not their magnitude. Range: [-1, 1], where:
- `1.0` = identical direction (same meaning)
- `0.0` = orthogonal (unrelated)
- `-1.0` = opposite (antonyms, rarely seen in practice)

Why cosine over L2/dot product?
- **L2** penalizes length differences — a short tweet and a long article on the same topic would score poorly against each other
- **Dot product** is biased by vector magnitude (verbose text → larger vectors → higher scores regardless of meaning)
- **Cosine** normalizes away length — only direction (meaning) matters. Correct for RAG.

### HNSW Index

Brute-force nearest-neighbor search over millions of vectors is O(n). ChromaDB uses **HNSW (Hierarchical Navigable Small World)** graphs — an approximate nearest-neighbor algorithm that achieves ~O(log n) query time by building a multi-layer proximity graph at index time.

ChromaDB stores this index on disk (`./data/chroma_db/`) and loads it into memory on startup. The `@st.cache_resource` decorator ensures this happens once per server lifetime, not per request.

---

## 3. Architecture Overview

```
User (browser)
    │
    ▼
Streamlit UI  (app.py — page config, wires modules)
├── ui/sidebar.py   ← upload files / paste URLs, delete docs
└── ui/chat.py      ← chat input, streaming output, citations
    │
    │  (imports only pipeline.py — never internals)
    │
    ▼
rag/pipeline.py  ← SOLE UI CONTRACT
├── ingest_document(source, source_name, source_type, size_bytes) → DocumentMeta
├── answer_query(query, history) → (stream, list[Citation])
└── remove_document(doc_id) → None
         │                              │
         ▼                              ▼
rag/ingest/                    rag/retriever.py
├── loader_factory.py          rag/generator.py
├── pdf_loader.py                       │
├── text_loader.py                      │
├── docx_loader.py                      ▼
└── url_loader.py          rag/vector_store.py  ◄──► ChromaDB  (./data/chroma_db)
         │                 rag/embedder.py       ◄──► SentenceTransformer (local, cached)
         ▼
rag/chunker.py                                   ──► Anthropic API (claude-sonnet-4-6)
```

**Data flow summary**:
- Upload → `pipeline.ingest_document()` → loader → chunker → vector_store → ChromaDB
- Chat → `pipeline.answer_query()` → retriever → vector_store → citations → generator → Anthropic API → streamed response

---

## 4. Ingest Pipeline (Step-by-Step)

Entry point: `pipeline.ingest_document(source, source_name, source_type, size_bytes)`

### Step 1: Compute `doc_id`
```python
doc_id = hashlib.sha256(f"{source_name}{size_bytes}".encode()).hexdigest()[:16]
```
Deterministic. Same file = same `doc_id`. Enables idempotent ingestion (see §6D).

### Step 2: Check for duplicate
```python
if vector_store.document_exists(doc_id):
    return existing_meta  # skip everything
```
`document_exists()` queries ChromaDB metadata: `collection.get(where={"doc_id": doc_id}, limit=1)`.

### Step 3: Get the right loader
```python
loader = loader_factory.get_loader(source_type)
```
`loader_factory._REGISTRY` maps strings → loader classes:
```python
_REGISTRY = {
    "pdf":  PDFLoader,
    "docx": DocxLoader,
    "txt":  TextLoader,
    "md":   TextLoader,
    "url":  URLLoader,
}
```

### Step 4: Load raw text
```python
raw_text = loader.load(source)
```
- `PDFLoader`: iterates `pypdf.PdfReader` pages, concatenates `page.extract_text()`
- `DocxLoader`: iterates `docx.Document.paragraphs`, joins text
- `TextLoader`: `open(source).read()`
- `URLLoader`: `httpx.get(url)` → `markdownify.markdownify(html)` → strips boilerplate

### Step 5: Chunk
```python
chunks = chunker.chunk_text(raw_text, doc_id, source_name)
```
Uses `langchain_text_splitters.RecursiveCharacterTextSplitter`:
- Tries splitting on `["\n\n", "\n", " ", ""]` in order — prefers natural boundaries
- `chunk_size=1000` characters, `chunk_overlap=200` characters
- Each chunk gets: `chunk_id = sha256(f"{doc_id}:{i}:{text[:50]}")[:16]`

### Step 6: Embed & store
```python
vector_store.add_chunks(chunks)
```
Calls `collection.add(ids, documents, metadatas)`. ChromaDB automatically invokes `SentenceTransformerEF.__call__(documents)` to produce embeddings before storing.

### Step 7: Return metadata
```python
return DocumentMeta(doc_id=doc_id, source_name=source_name, ...)
```
UI stores this in `st.session_state.documents` for display and deletion.

---

## 5. Query Pipeline (Step-by-Step)

Entry point: `pipeline.answer_query(query, history) → (stream, list[Citation])`

### Step 1: Retrieve relevant chunks
```python
citations = retriever.retrieve(query)
```

Inside `retriever.retrieve()`:
```python
results = vector_store.query_collection(query_text=query, top_k=TOP_K)
```
ChromaDB embeds the query using the same `SentenceTransformerEF`, runs HNSW ANN search, returns `{ids, documents, metadatas, distances}`.

**Score conversion**:
```python
score = 1.0 - distance
```
ChromaDB cosine space: `distance=0` means identical, `distance=2` means opposite. So `score = 1 - distance` maps to `[-1, 1]` similarity range.

**Filtering**:
```python
if score >= MIN_SIMILARITY_THRESHOLD:  # default 0.3
    citations.append(Citation(..., score=score))
```
Sort descending by score. Return `list[Citation]`.

### Step 2: Generate response
```python
stream = generator.generate(query, citations, history)
```

Inside `generator.generate()`:

**Build context string**:
```
[1] Source: my_doc.pdf (chunk 3)
Score: 0.82
---
...chunk text...

[2] Source: my_doc.pdf (chunk 7)
...
```

**Build system prompt**: `SYSTEM_TEMPLATE` with context injected. Instructs Claude to answer only from provided context, cite `[N]` inline, say "I don't know" if context is insufficient.

**Sanitize history** (`_sanitize_history`):
- Truncate to last `MAX_HISTORY_TURNS * 2` messages
- Drop leading assistant messages (Anthropic API requires first message is `user`)
- Enforce strict alternating `user/assistant` roles (API rejects violations)

**Stream**:
```python
with anthropic_client.messages.stream(
    model=CLAUDE_MODEL,
    max_tokens=MAX_TOKENS,
    system=system_prompt,
    messages=sanitized_history + [{"role": "user", "content": query}]
) as stream:
    yield from stream.text_stream
```

### Step 3: UI renders
```python
# ui/chat.py
response_text = st.write_stream(pipeline.answer_query(query, history))
with st.expander("Sources"):
    for c in citations:
        st.write(f"[{c.score:.2f}] {c.source_name} — chunk {c.chunk_index}")
        st.caption(c.text[:300])
```

---

## 6. Design Choices & Rationale

### A. `pipeline.py` as the Sole UI Contract

`ui/sidebar.py` and `ui/chat.py` import **only** `pipeline`. They never touch `retriever`, `generator`, `vector_store`, `embedder`, or any loader directly.

**Rationale**: decouples the UI from the RAG internals entirely. Want to swap ChromaDB for Pinecone? Change `vector_store.py` only. Want to try GPT-4? Change `generator.py` only. The UI never changes.

This is a lightweight application of the Ports & Adapters pattern: `pipeline.py` is the port, everything below it is an adapter.

### B. SentenceTransformerEF Inside ChromaDB's Embedding Interface

`SentenceTransformerEF` implements `chromadb.EmbeddingFunction`:
```python
class SentenceTransformerEF(EmbeddingFunction):
    def __call__(self, input: Documents) -> Embeddings:
        return self.model.encode(input).tolist()
```

Passed to `chromadb.Client().get_or_create_collection(embedding_function=ef)`.

ChromaDB calls `ef()` automatically on `collection.add()` (at index time) and `collection.query()` (at query time).

**Rationale**: this guarantees the same preprocessing pipeline is used for both document embeddings and query embeddings. If you called the embedding model separately and passed raw vectors, any preprocessing discrepancy (tokenization, normalization) would silently degrade retrieval quality. The interface makes it impossible to get this wrong.

### C. `@st.cache_resource` on Heavy Objects

Applied to:
```python
@st.cache_resource
def get_chroma_client() -> chromadb.ClientAPI: ...

@st.cache_resource
def get_embedding_function() -> SentenceTransformerEF: ...
```

Streamlit re-runs the **entire Python script** on every user interaction (button click, text input, etc.). Without `@st.cache_resource`, every keystroke would:
1. Download/load the ~90 MB SentenceTransformer model from disk
2. Reconnect to ChromaDB and load the HNSW index into memory

`@st.cache_resource` stores the object in a global cache keyed by the function — initialized once per server process, shared across all browser sessions.

### D. `doc_id` Hashing → Idempotent Ingestion

```python
doc_id = sha256(source_name + str(size_bytes))[:16]
```

Before any loading, chunking, or embedding:
```python
if vector_store.document_exists(doc_id):
    return existing_metadata
```

**Rationale**: re-uploading the same file is a no-op. No duplicate chunks accumulate in the vector store. No separate metadata DB needed — ChromaDB's own metadata is the source of truth (`collection.get(where={"doc_id": doc_id})`).

**Limitation**: uses name + size, not a content hash. Renaming a file or changing a byte while keeping the same size would produce a different or same `doc_id`. Good enough for the use case; a content-based `sha256(file_bytes)` would be more robust but requires reading the full file before the duplicate check.

### E. Cosine Similarity (not L2 / Dot Product)

Collection created with:
```python
collection = client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}
)
```

**Rationale**: already covered in §2. Short chunks and long chunks about the same topic should score similarly. Cosine normalizes away length. L2 and dot product don't.

**Score formula**:
```python
score = 1.0 - distance  # ChromaDB cosine distance ∈ [0, 2], score ∈ [-1, 1]
```
Scores can technically be negative (very dissimilar vectors). The `MIN_SIMILARITY_THRESHOLD=0.3` filter drops anything below that — so in practice, only chunks with meaningful semantic overlap reach the LLM.

### F. `RecursiveCharacterTextSplitter` with Overlap

```python
RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)
```

**Separators**: tries `\n\n` (paragraph boundaries) first, then `\n`, then spaces, then characters as a last resort. Keeps chunks at natural boundaries when possible.

**Overlap**: the last 200 characters of chunk N are duplicated as the first 200 characters of chunk N+1. This prevents the retriever from missing a sentence that happens to straddle a chunk boundary — the sentence appears in full in at least one of the two chunks.

**Trade-off**: overlap increases storage and embedding cost by ~20% for `overlap=200` on `chunk_size=1000`. Worth it for retrieval quality.

### G. Alternating Role Enforcement in `_sanitize_history`

The Anthropic Messages API requires messages to strictly alternate `user → assistant → user → ...`. It rejects requests where:
- The first message is `assistant`
- Two consecutive messages have the same role

`generator._sanitize_history()`:
1. Truncate to `last MAX_HISTORY_TURNS * 2` messages (keeps context window manageable)
2. Drop leading `assistant` messages
3. Walk through and skip any message that breaks alternation

**Why this can happen**: Streamlit session state can get into inconsistent states across re-runs, or history can be loaded from a partial prior session.

### H. Loader Pattern + Factory

```python
# rag/ingest/base.py
class BaseLoader(ABC):
    @abstractmethod
    def load(self, source: str) -> str: ...

# rag/ingest/loader_factory.py
_REGISTRY: dict[str, type[BaseLoader]] = {
    "pdf":  PDFLoader,
    "docx": DocxLoader,
    "txt":  TextLoader,
    "md":   TextLoader,
    "url":  URLLoader,
}

def get_loader(source_type: str) -> BaseLoader:
    return _REGISTRY[source_type]()
```

**Adding a new format**: create `rag/ingest/xyz_loader.py` implementing `BaseLoader.load()`, add one line to `_REGISTRY`. Nothing else changes. No conditionals scattered through the codebase.

### I. `lru_cache` on `get_settings()`

```python
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
```

`pydantic_settings.BaseSettings` reads `.env` and environment variables on every instantiation. `@lru_cache(maxsize=1)` makes `get_settings()` a singleton — the file is read once per process.

Safe because settings are treated as immutable at runtime. If you change `.env` while the server is running, restart required (expected behavior).

---

## 7. Data Models (`rag/models.py`)

All models are Pydantic `BaseModel` for validation and IDE type-checking.

```python
class Chunk(BaseModel):
    chunk_id: str        # sha256(doc_id:i:text[:50])[:16]
    doc_id: str          # sha256(name+size)[:16]
    source_name: str     # display name (filename or URL)
    text: str            # chunk content
    chunk_index: int     # position within document
    metadata: dict       # extra fields passed to ChromaDB

class DocumentMeta(BaseModel):
    doc_id: str
    source_name: str
    source_type: str     # "pdf", "url", etc.
    num_chunks: int
    size_bytes: int

class ChatMessage(BaseModel):
    role: str            # "user" | "assistant"
    content: str

class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    source_name: str
    text: str
    score: float         # cosine similarity ∈ [-1, 1], filtered to >= 0.3
    chunk_index: int
```

`Citation` is what the retriever returns and what the UI displays under "Sources". It carries enough info to trace an answer back to an exact chunk in an exact document.

---

## 8. How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env — at minimum set ANTHROPIC_API_KEY

# Launch
streamlit run app.py
# Opens http://localhost:8501
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(required)* | Anthropic API key |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | ChromaDB storage directory |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer model name |
| `CHUNK_SIZE` | `1000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Chunks to retrieve per query |
| `MIN_SIMILARITY_THRESHOLD` | `0.3` | Minimum cosine score to include |
| `CLAUDE_MODEL` | `claude-sonnet-4-6` | Anthropic model ID |
| `MAX_TOKENS` | `2048` | Max tokens in LLM response |
| `MAX_HISTORY_TURNS` | `10` | Chat turns kept in context |

---

## 9. How to Extend

### Add a new document type
1. Create `rag/ingest/xyz_loader.py`:
   ```python
   from rag.ingest.base import BaseLoader

   class XyzLoader(BaseLoader):
       def load(self, source: str) -> str:
           # return raw text string
           ...
   ```
2. Add to `rag/ingest/loader_factory.py`:
   ```python
   from rag.ingest.xyz_loader import XyzLoader
   _REGISTRY["xyz"] = XyzLoader
   ```
3. Update `ui/sidebar.py` file uploader `type=` list if it's a file format.

### Change the LLM
Set `CLAUDE_MODEL` in `.env`. Examples:
- `claude-opus-4-6` — highest capability, slower, more expensive
- `claude-haiku-4-5-20251001` — fastest, cheapest

### Change the embedding model
Set `EMBEDDING_MODEL` in `.env`, then:
```bash
rm -rf data/chroma_db/   # old embeddings are incompatible with new model
```
Re-upload all documents. The new model will download automatically on first run.

### Change chunk size
Set `CHUNK_SIZE` and/or `CHUNK_OVERLAP` in `.env`, then delete `data/chroma_db/` and re-ingest. Old chunks remain at the old size; mixing chunk sizes in the same collection degrades retrieval.

### Tune retrieval
- `TOP_K`: more chunks = more context = better coverage, but longer prompts and higher cost
- `MIN_SIMILARITY_THRESHOLD`: raise (e.g., `0.5`) for stricter relevance, lower for broader recall

### Swap the vector store
Implement the same interface as `rag/vector_store.py` (add_chunks, query_collection, document_exists, delete_document) for Pinecone, Weaviate, etc. Only `pipeline.py` calls `vector_store` — no other changes needed.

---

## 10. Known Gotchas

**ChromaDB distance vs. similarity**: ChromaDB's cosine space returns distances in `[0, 2]`, not similarities. `score = 1 - distance`, so scores can be negative for very dissimilar vectors. The `MIN_SIMILARITY_THRESHOLD` filter handles this, but be aware that a "score" of `-0.1` is valid and means "nearly orthogonal / unrelated."

**First-run model download**: SentenceTransformer downloads `all-MiniLM-L6-v2` (~90 MB) on first use. Cached in `~/.cache/huggingface/sentence-transformers/`. Subsequent runs are instant.

**Scanned PDFs return empty text**: `pypdf` extracts text layers only. A PDF that is a scan of a physical document contains no text layer — `page.extract_text()` returns `""`. Use OCR preprocessing (e.g., `pytesseract`) before ingestion for scanned docs.

**python-docx misses structured content**: Tables, headers, footers, and text boxes are not captured by iterating `document.paragraphs`. If your DOCX files rely heavily on tables, extend `DocxLoader` to also iterate `document.tables`.

**`.env` is gitignored — never commit it**: `ANTHROPIC_API_KEY` lives there. Committed secrets are a permanent security incident even if you later remove them (git history). `data/chroma_db/` is also gitignored (large binary files, user-specific data).

**Streamlit re-run model**: Streamlit re-executes `app.py` top-to-bottom on every user interaction. Any module-level code that is expensive or has side effects must be wrapped in `@st.cache_resource` or `@st.cache_data`. The embedder and ChromaDB client are already handled; be careful when adding new module-level initializations.

**Session state scope**: `st.session_state` is per-browser-tab, not per-server. Two users uploading different documents in different tabs each get their own session state — but they share the same ChromaDB collection (same disk, same process). Uploaded documents are visible to all sessions. This is by design for a single-user local app; it would need access control for multi-user deployment.
