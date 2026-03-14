# Nexla MCP Document Intelligence Server

## Project Overview
MCP server that enables AI agents to perform natural language Q&A over ~250 PDF research papers using RAG. Built for Nexla's Forward Deployed Engineer take-home.

## Tech Stack
- **MCP Framework**: FastMCP >=3.1 (latest: 3.1.1)
- **PDF Parsing**: PyMuPDF (fitz) >=1.27
- **Vector Store**: ChromaDB >=1.5 (persistent, local)
- **Embeddings**: Voyage AI `voyage-context-3` (contextualized chunk embeddings, 1024 dims, 32K context/doc, 200M tokens free, $0.18/1M after)
- **LLM**: Google Gemini 2.5 Flash via `google-genai` SDK (free tier: 10 RPM, 250 RPD, 250K TPM)
- **Language**: Python 3.11+
- **Package Manager**: uv

## Project Structure
```
src/
├── server.py            # FastMCP server entry point, tool registration
├── config.py            # Pydantic settings, env var management
├── models.py            # Pydantic models (Chunk, QueryResult, DocumentInfo, etc.)
├── ingestion/
│   ├── pdf_parser.py    # PyMuPDF text extraction with page/section tracking
│   └── chunker.py       # Non-overlapping chunk splitting with paragraph boundaries
├── retrieval/
│   ├── embeddings.py    # Voyage AI contextualized embedding (batch, list-of-lists)
│   └── vector_store.py  # ChromaDB indexing and similarity search
├── qa/
│   └── engine.py        # RAG synthesis with Gemini 2.5 Flash, citation formatting
└── tools/
    ├── query_documents.py       # Main Q&A tool
    ├── search_documents.py      # Raw chunk retrieval without LLM
    ├── list_documents.py        # List ingested documents
    ├── get_document_summary.py  # Summarize a specific document (cached)
    └── ingest_documents.py      # On-demand PDF ingestion tool
```

## Architecture
1. **Ingestion**: PDF → PyMuPDF extracts text per page → chunker splits into non-overlapping chunks (~500 tokens) preserving paragraph boundaries → all chunks from one doc sent as a list to `voyage-context-3` `contextualized_embed()` → ChromaDB stores contextualized embeddings + metadata
2. **Retrieval**: Query → Voyage `contextualized_embed(input_type="query")` → ChromaDB cosine similarity → top-k chunks with metadata
3. **Q&A**: Query + retrieved chunks → Gemini 2.5 Flash with strict citation instructions → answer with inline [DocName, p.X] references
4. **MCP Layer**: FastMCP tools wrap the pipeline, handle validation, format structured responses

## Key Constraints
- Every answer MUST include source attribution: document name + page number(s)
- Chunks must preserve paragraph boundaries — never split mid-sentence
- NO chunk overlap — `voyage-context-3` handles context continuity by seeing all chunks from a document together
- Multi-document queries must pull and cite from multiple sources
- Tool schemas must have clear descriptions and typed parameters
- If the answer isn't in the documents, say so — never hallucinate

## MCP Tools
1. `query_documents(question, document_name?, top_k?)` — Main Q&A with source citations
2. `search_documents(query, document_name?, top_k?)` — Raw chunk retrieval without LLM synthesis
3. `list_documents()` — List all ingested documents with metadata
4. `get_document_summary(document_name)` — LLM-generated summary (cached after first generation)
5. `ingest_documents(directory?)` — Trigger PDF ingestion on-demand

## Commands
- Run server: `uv run python -m src.server`
- Run tests: `uv run pytest tests/ -v`

## Environment
- `VOYAGE_API_KEY` — required (Voyage AI contextualized embeddings)
- `GOOGLE_API_KEY` — required (Gemini 2.5 Flash LLM)
- `DOCS_DIR` — PDF directory (default: `docs/pdfs/`)
- `CHROMA_DIR` — ChromaDB persistence (default: `.chroma/`)

## Code Style
- Type hints on all function signatures
- Pydantic models for config and structured data (chunks, results)
- pathlib.Path for all file operations
- Specific exceptions — never bare `except Exception`
- Functions stay focused: max ~40 lines
- No docstrings on private/obvious functions — only on public API where intent isn't clear from the name
- Imports: stdlib → third-party → local, separated by blank lines
