# PRD: MCP Document Intelligence Server

## 1. Problem Statement

Enterprise customers deal with large volumes of unstructured PDF documents (research papers, reports, whitepapers) that are difficult to query programmatically. We need an MCP server that lets AI agents ask natural language questions across a corpus of ~250 research paper PDFs and get grounded, source-attributed answers.

## 2. Goals

- **G1**: Expose MCP tools that allow any MCP-compatible AI agent to perform document Q&A
- **G2**: Every answer must include source attribution (document name + page numbers)
- **G3**: Support multi-document queries — synthesize answers across multiple PDFs
- **G4**: Auto-ingest PDFs at startup + support on-demand ingestion via tool
- **G5**: Zero API cost using free tiers (Voyage AI 200M tokens free + Gemini Flash 250 req/day free)
- **G6**: Single `uv run` or `python -m` command to start the server

## 3. Non-Goals

- Cloud deployment or CI/CD pipeline
- User authentication or multi-tenancy
- Real-time PDF monitoring / watch mode
- Supporting non-PDF document formats
- A web UI or frontend

## 4. Tech Stack

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **Language** | Python 3.11+ | Assignment requirement |
| **MCP Framework** | FastMCP >=3.1 (latest: 3.1.1) | Latest Python MCP SDK, decorator-based tool registration, built-in validation |
| **PDF Parsing** | PyMuPDF >=1.27 (latest: 1.27.2) | Fast, reliable text extraction with page-level granularity, handles research paper layouts well |
| **Embeddings** | Voyage AI `voyage-context-3` | Contextualized chunk embeddings — embeds chunks while capturing full document context automatically. Outperforms OpenAI text-embedding-3-large by 14.24% on chunk-level retrieval. 1024 dims, 32K context per doc, 200M tokens free |
| **Vector Store** | ChromaDB >=1.5 (latest: 1.5.5) | Zero infrastructure, persistent storage, cosine similarity search, handles ~5K chunks easily |
| **LLM** | Google Gemini 2.5 Flash (`gemini-2.5-flash`) | Free tier (10 RPM, 250 RPD, 250K TPM), strong grounding/faithfulness, 1M token context, $0.30/$2.50 per 1M tokens if exceeded |
| **Google SDK** | google-genai >=1.0 (latest: 1.67.0) | New official Google GenAI SDK (replaces deprecated google-generativeai) |
| **Voyage SDK** | voyageai >=0.3 (latest: 0.3.7) | Official Voyage AI Python client with `contextualized_embed()` support |
| **Package Manager** | uv | Fast, modern Python package management |

### API Keys Required
| Key | How to get | Cost |
|-----|-----------|------|
| `VOYAGE_API_KEY` | [dash.voyageai.com](https://dash.voyageai.com) | Free (200M tokens) |
| `GOOGLE_API_KEY` | [aistudio.google.com](https://aistudio.google.com) | Free (250 req/day, 10 RPM) |

### Why `voyage-context-3` Over Standard Embedding Models

Traditional RAG pipelines chunk documents and embed each chunk independently. This loses the surrounding document context — a chunk saying "the results show improvement" is ambiguous without knowing what study/method preceded it.

`voyage-context-3` solves this by taking **all chunks from a document as a list** and producing context-aware embeddings for each chunk. The model sees the full document structure when embedding each chunk, which means:

1. **No chunk overlap needed** — the model handles context continuity internally
2. **Better retrieval precision** — each chunk embedding captures its meaning within the document
3. **Simpler chunker** — no overlap logic, just clean paragraph-boundary splits
4. **14.24% better retrieval** than OpenAI text-embedding-3-large on chunk-level benchmarks

## 5. Architecture

```
┌─────────────────────────────────────────────────────┐
│                   MCP Client                        │
│            (Claude, ChatGPT, etc.)                  │
└──────────────────┬──────────────────────────────────┘
                   │ MCP Protocol (stdio)
┌──────────────────▼──────────────────────────────────┐
│              FastMCP Server (server.py)              │
│                                                      │
│  Tools:                                              │
│  ┌──────────────┐ ┌───────────────┐                  │
│  │query_documents│ │list_documents │                  │
│  └──────┬───────┘ └───────────────┘                  │
│  ┌──────────────────┐ ┌─────────────────┐            │
│  │get_document_summary│ │ingest_documents│            │
│  └──────┬───────────┘ └────────┬────────┘            │
└─────────┼──────────────────────┼────────────────────┘
          │                      │
┌─────────▼──────────────────────▼────────────────────┐
│                  Core Pipeline                       │
│                                                      │
│  ┌──────────┐   ┌──────────┐   ┌──────────────────┐ │
│  │PDF Parser│──▶│ Chunker  │──▶│Embedding + Index │ │
│  │(PyMuPDF) │   │(no-overlap)  │(Voyage ctx-3     │ │
│  └──────────┘   └──────────┘   │ + ChromaDB)      │ │
│                                 └────────┬─────────┘ │
│  ┌──────────┐   ┌──────────┐             │           │
│  │ Answer   │◀──│Retriever │◀────────────┘           │
│  │(Gemini)  │   │(top-k)   │                         │
│  └──────────┘   └──────────┘                         │
└──────────────────────────────────────────────────────┘
```

## 6. Data Flow

### 6.1 Ingestion Pipeline

```
PDF file
  → PyMuPDF extracts text per page (preserving page numbers)
  → Chunker splits full document text into non-overlapping chunks
      - Target chunk size: ~500 tokens (~2000 chars)
      - NO overlap (voyage-context-3 handles context internally)
      - Respects paragraph boundaries (never splits mid-sentence)
      - Each chunk carries metadata: {doc_name, page_numbers, chunk_index, section_header}
  → All chunks from one document collected into a list
  → Voyage AI contextualized_embed() called with list-of-lists format:
      inputs=[[chunk1, chunk2, chunk3, ...]]  # all chunks from one doc
      model="voyage-context-3"
      input_type="document"
  → ChromaDB stores contextualized embeddings + metadata + raw text
  → Document-level metadata stored separately (name, page count, ingestion timestamp)
```

**Key detail**: The Voyage API takes up to 32K tokens per inner list (one document's chunks) and up to 120K tokens total per request. For batch ingestion of multiple documents, we send multiple inner lists per request (up to 1,000 inner lists or 120K total tokens per call).

### 6.2 Query Pipeline

```
User question (natural language)
  → Voyage AI contextualized_embed() with input_type="query":
      inputs=[["the user question"]]
      model="voyage-context-3"
      input_type="query"
  → ChromaDB cosine similarity search → top-k chunks (k=8 default)
      - Optional: filter by document name if specified
  → Deduplicate and group chunks by source document
  → Construct LLM prompt:
      - System: "Answer based ONLY on the provided context. Cite sources as [DocName, p.X]."
      - Context: retrieved chunks with source metadata
      - Question: user's original query
  → Gemini 2.5 Flash generates grounded answer
  → Parse and return answer with structured source attributions
```

## 7. MCP Tool Schemas

### 7.1 `query_documents`
The primary Q&A tool. Accepts a natural language question, retrieves relevant chunks, synthesizes an answer with citations.

```python
@mcp.tool()
async def query_documents(
    question: str,              # The natural language question to answer
    document_name: str = None,  # Optional: restrict search to a specific document
    top_k: int = 8,             # Number of chunks to retrieve (default 8)
) -> QueryResult:
    """Ask a question across all ingested documents. Returns a grounded answer
    with source citations indicating document name and page numbers."""
```

**Returns:**
```json
{
  "answer": "The study found that... [Research_Paper.pdf, p.3] and further analysis showed... [Report.pdf, p.7]",
  "sources": [
    {"document": "Research_Paper.pdf", "pages": [3, 4], "relevance_score": 0.89},
    {"document": "Report.pdf", "pages": [7], "relevance_score": 0.82}
  ],
  "chunks_used": 5
}
```

### 7.2 `list_documents`
Lists all ingested documents with metadata.

```python
@mcp.tool()
async def list_documents() -> list[DocumentInfo]:
    """List all documents currently ingested and available for querying."""
```

**Returns:**
```json
{
  "documents": [
    {"name": "Research_Paper.pdf", "pages": 8, "chunks": 24, "ingested_at": "2026-03-14T10:30:00Z"},
    ...
  ],
  "total_documents": 250,
  "total_chunks": 4500
}
```

### 7.3 `get_document_summary`
Generates or retrieves a summary of a specific document.

```python
@mcp.tool()
async def get_document_summary(
    document_name: str,     # Name of the document to summarize
) -> DocumentSummary:
    """Get a concise summary of a specific ingested document, including its
    key topics and structure."""
```

**Returns:**
```json
{
  "document": "Research_Paper.pdf",
  "summary": "This paper presents a study on...",
  "key_topics": ["machine learning", "natural language processing"],
  "pages": 8,
  "sections": ["Abstract", "Introduction", "Methodology", "Results", "Conclusion"]
}
```

### 7.4 `ingest_documents`
Triggers ingestion of new PDFs from the docs directory.

```python
@mcp.tool()
async def ingest_documents(
    directory: str = None,  # Optional: path to PDF directory (defaults to DOCS_DIR)
) -> IngestionResult:
    """Ingest or re-ingest PDF documents from the configured directory.
    Skips documents that are already indexed unless they have been modified."""
```

**Returns:**
```json
{
  "ingested": 5,
  "skipped": 245,
  "failed": 0,
  "errors": [],
  "total_chunks_created": 75
}
```

## 8. Chunking Strategy

### Design Decisions

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Chunk size | ~500 tokens (~2000 chars) | Balances retrieval precision vs context completeness for research papers |
| Overlap | **None (0)** | `voyage-context-3` handles context continuity — it sees all chunks from a document simultaneously during embedding |
| Boundary respect | Paragraph-level | Never split mid-sentence; prefer splitting at paragraph breaks, then sentence breaks |
| Page tracking | Per-chunk | Each chunk records which page(s) it spans (chunks near page boundaries may span 2 pages) |

### Why No Overlap

Traditional embedding models embed each chunk in isolation, so overlap is needed to avoid losing information at boundaries. `voyage-context-3` takes a fundamentally different approach:

- **Input**: All chunks from one document as an ordered list
- **Output**: Context-aware embedding for each chunk that captures its meaning within the full document
- **Result**: A chunk at a section boundary already "knows" what came before and after it

This eliminates the need for overlap, reducing total chunks by ~20% and simplifying the chunker.

### Scale Estimates

- 250 PDFs × ~7.5 pages avg = ~1,875 pages
- ~800 tokens/page average for research papers = ~1.5M tokens total
- At ~500 tokens/chunk, no overlap = ~3,000 chunks
- Voyage embedding: ~1.5M tokens (well within 200M free tier)
- ChromaDB: ~3,000 vectors × 1024 dims = ~12MB (trivial)

## 9. Source Attribution Design

Every answer must trace back to specific documents and pages. The attribution chain:

```
Chunk metadata (stored in ChromaDB):
  - doc_name: "paper.pdf"       ← original filename
  - page_numbers: [3, 4]        ← pages this chunk spans
  - chunk_index: 7              ← position in document
  - section_header: "Methods"   ← nearest section heading (if detectable)

LLM prompt instruction:
  "Cite every claim using [DocName, p.X] format.
   If information comes from multiple documents, cite each separately.
   If you cannot answer from the provided context, say so explicitly."

Response parsing:
  - Extract inline citations from LLM response
  - Build structured `sources` array with document names, page numbers, relevance scores
  - Validate that cited documents actually exist in retrieved chunks
```

### Section Detection (Best-Effort)

During PDF parsing, attempt to detect section headers by identifying:
- Lines in larger/bold font (PyMuPDF provides font size metadata)
- Common academic headings: Abstract, Introduction, Methods, Results, Discussion, Conclusion
- Numbered section patterns: "1.", "1.1", "2.", etc.

This is best-effort — not all PDFs have detectable structure. Page numbers are always reliable.

## 10. Project Structure

```
nexla-mcp-doc-intelligence/
├── pyproject.toml               # uv project config, dependencies
├── .env.example                 # Template for required env vars
├── .mcp.json                    # MCP server config (for Claude Code)
├── CLAUDE.md                    # AI assistant instructions
├── README.md                    # Setup, architecture, tool docs, examples
├── PRD.md                       # This document
├── docs/
│   └── pdfs/                    # Input PDF documents (~250 files)
├── src/
│   ├── __init__.py
│   ├── server.py                # FastMCP server entry point, tool registration
│   ├── config.py                # Pydantic settings (env vars, defaults)
│   ├── models.py                # Pydantic models (Chunk, QueryResult, DocumentInfo, etc.)
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_parser.py        # PyMuPDF text extraction with page/section tracking
│   │   └── chunker.py           # Non-overlapping chunk splitting with paragraph boundaries
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── embeddings.py        # Voyage AI contextualized embedding (batch, list-of-lists)
│   │   └── vector_store.py      # ChromaDB indexing and similarity search
│   ├── qa/
│   │   ├── __init__.py
│   │   └── engine.py            # RAG synthesis with Gemini 2.5 Flash, citation formatting
│   └── tools/
│       ├── __init__.py
│       ├── query_documents.py   # query_documents tool implementation
│       ├── list_documents.py    # list_documents tool implementation
│       ├── get_document_summary.py  # get_document_summary tool implementation
│       └── ingest_documents.py  # ingest_documents tool implementation
├── tests/
│   ├── __init__.py
│   ├── test_pdf_parser.py
│   ├── test_chunker.py
│   ├── test_vector_store.py
│   └── test_engine.py
└── .chroma/                     # ChromaDB persistent storage (gitignored)
```

## 11. Configuration

```python
# config.py — Pydantic Settings
class Settings(BaseSettings):
    # API Keys
    voyage_api_key: str                    # VOYAGE_API_KEY
    google_api_key: str                    # GOOGLE_API_KEY

    # Paths
    docs_dir: Path = Path("docs/pdfs")     # PDF input directory
    chroma_dir: Path = Path(".chroma")     # ChromaDB persistence

    # Embedding
    embedding_model: str = "voyage-context-3"
    embedding_dimensions: int = 1024
    embedding_batch_max_tokens: int = 120000  # Max tokens per API call

    # LLM
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.1           # Low temp for grounded answers
    llm_max_tokens: int = 2048

    # Chunking
    chunk_size: int = 2000                 # chars (~500 tokens)
    # No chunk_overlap — voyage-context-3 handles context internally

    # Retrieval
    top_k: int = 8                         # Default chunks to retrieve

    model_config = SettingsConfigDict(env_file=".env")
```

## 12. Error Handling

| Scenario | Behavior |
|----------|----------|
| PDF parsing fails (corrupted file) | Log error, skip file, report in ingestion result |
| Embedding API rate limited | Exponential backoff with max 3 retries |
| LLM API rate limited (10 RPM / 250 RPD) | Exponential backoff with max 3 retries |
| No relevant chunks found (low similarity) | Return "I could not find relevant information in the ingested documents" with empty sources |
| Document not found (for summary/filter) | Return clear error message listing available documents |
| ChromaDB corruption | Log error, offer re-ingestion via tool |
| Empty PDF (no extractable text) | Skip with warning in ingestion result |
| Document exceeds 32K tokens (voyage-context-3 limit) | Split into sub-documents at logical section boundaries, embed separately |

## 13. Dependencies

```toml
[project]
requires-python = ">=3.11"
dependencies = [
    "fastmcp>=3.1",
    "pymupdf>=1.27",
    "chromadb>=1.5",
    "voyageai>=0.3.7",
    "google-genai>=1.0",
    "pydantic>=2.0",
    "pydantic-settings>=2.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24",
]
```

## 14. Implementation Order

1. **Phase 1 — Scaffold**: Project setup (uv init), config, Pydantic models, FastMCP server skeleton
2. **Phase 2 — Ingestion**: PDF parser → chunker (no overlap) → Voyage contextualized embedding → ChromaDB storage
3. **Phase 3 — Retrieval**: Vector search with contextualized query embedding, chunk retrieval, metadata handling
4. **Phase 4 — Q&A Engine**: Gemini 2.5 Flash integration, prompt engineering, citation parsing
5. **Phase 5 — Tools**: Wire up all 4 MCP tools, input validation, response formatting
6. **Phase 6 — Testing**: Unit tests for parser, chunker, engine; integration test with sample PDF
7. **Phase 7 — Polish**: README, example interactions, error edge cases

## 15. Open Questions

- **Q1**: Should summaries be cached after first generation, or regenerated each time? (Recommend: cache in ChromaDB metadata)
- **Q2**: Should we detect and handle tables/figures in PDFs, or treat them as text-only? (Recommend: text-only for v1, note as future enhancement)
- **Q3**: Should there be a `search_documents` tool that returns raw chunks without LLM synthesis? (Could be useful for agents that want to do their own reasoning)
