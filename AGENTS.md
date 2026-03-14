# AGENTS.md — Module Boundaries & Dependency Direction

## Module Dependency Graph

```
server.py
  └── tools/*
        ├── query_documents.py    → qa/engine.py
        ├── search_documents.py   → retrieval/vector_store.py, retrieval/embeddings.py
        ├── list_documents.py     → retrieval/vector_store.py
        ├── get_document_summary.py → qa/engine.py, retrieval/vector_store.py
        └── ingest_documents.py   → ingestion/pdf_parser.py, ingestion/chunker.py,
                                    retrieval/embeddings.py, retrieval/vector_store.py

qa/engine.py
  └── retrieval/vector_store.py
  └── retrieval/embeddings.py
  └── google-genai (external)

retrieval/vector_store.py
  └── chromadb (external)

retrieval/embeddings.py
  └── voyageai (external)

ingestion/chunker.py
  └── models.py (Chunk dataclass)

ingestion/pdf_parser.py
  └── pymupdf (external)

config.py
  └── pydantic-settings (external)

models.py
  └── pydantic (external)
```

## Dependency Rules

1. **Dependencies flow downward only**: tools → qa/retrieval → ingestion → models/config
2. **No lateral imports between peer modules**: `ingestion/` never imports from `retrieval/`, `qa/` never imports from `ingestion/`
3. **`config.py` and `models.py` are leaf modules**: imported by everything, import nothing from `src/`
4. **Tools are thin wrappers**: validation + delegation to core modules, no business logic
5. **External API calls are isolated**: Voyage AI only in `embeddings.py`, Gemini only in `engine.py`, ChromaDB only in `vector_store.py`, PyMuPDF only in `pdf_parser.py`

## Module Responsibilities

### `config.py`
- Pydantic Settings loading from env vars / .env
- Single `Settings` instance, imported by modules that need config
- No business logic

### `models.py`
- All Pydantic models: `Chunk`, `QueryResult`, `SearchResult`, `DocumentInfo`, `DocumentSummary`, `IngestionResult`
- Pure data structures, no behavior

### `ingestion/pdf_parser.py`
- PDF → list of `(page_number, text)` tuples
- Section header detection (best-effort via font size)
- Text-only extraction (no tables/figures for v1)

### `ingestion/chunker.py`
- Page texts → list of `Chunk` objects
- Paragraph-boundary splitting, no overlap
- ~500 tokens (~2000 chars) target per chunk
- Page number tracking across chunk boundaries

### `retrieval/embeddings.py`
- Wraps Voyage AI `contextualized_embed()` API
- Document embedding: list-of-lists format, `input_type="document"`
- Query embedding: single query, `input_type="query"`
- Batch management (120K token limit per call)

### `retrieval/vector_store.py`
- ChromaDB collection management (create, add, query, delete)
- Cosine similarity search with optional document name filter
- Document metadata tracking (name, page count, chunk count, ingestion timestamp)
- Summary cache storage and retrieval

### `qa/engine.py`
- Orchestrates retrieval + LLM synthesis
- Constructs Gemini prompt with retrieved chunks and citation instructions
- Parses LLM response into structured `QueryResult`
- Summary generation with caching

### `tools/*.py`
- One file per MCP tool
- Input validation, delegation to core modules, response formatting
- Registered on the FastMCP server via decorators

### `server.py`
- FastMCP server instantiation
- Tool registration (imports from `tools/`)
- Startup hook: auto-ingest from configured directory
