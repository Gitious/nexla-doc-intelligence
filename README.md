# MCP Document Intelligence Server

An MCP server that lets AI agents ask natural language questions across ~250 PDF documents and get grounded, source-attributed answers. Uses a RAG pipeline with contextualized embeddings, hybrid search (vector + BM25), and LLM synthesis with inline citations.

Tested with 229 research papers and financial reports (24,857 chunks). Every answer cites `[DocName, p.X]`.

## Setup

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- [Voyage AI API key](https://dash.voyageai.com) (free, 200M tokens)
- [Google AI API key](https://aistudio.google.com) (free, 250 req/day)

### Install

```bash
git clone https://github.com/yourusername/nexla-mcp-doc-intelligence.git
cd nexla-mcp-doc-intelligence
uv sync

cp .env.example .env
# Add your VOYAGE_API_KEY and GOOGLE_API_KEY to .env
```

### Add Documents

```bash
cp -r /path/to/your/pdfs/* docs/pdfs/
```

### Ingest

**Option A:** Download the pre-built ChromaDB index from [GitHub Releases](https://github.com/yourusername/nexla-mcp-doc-intelligence/releases) and extract `.chroma/` to the project root. Skips embedding entirely.

**Option B:** Run ingestion (~20-60 min depending on corpus size):

```bash
uv run python -c "
from src.config import get_settings
from src.retrieval.vector_store import VectorStore
from src.tools.ingest_documents import ingest_documents
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
settings = get_settings()
store = VectorStore(settings.chroma_dir)
result = ingest_documents(store, settings)
print(f'Done: {result.ingested} ingested, {result.skipped} skipped, {result.failed} failed')
"
```

The server also auto-ingests on startup if PDFs exist in `docs/pdfs/`.

### Run

```bash
uv run python -m src
```

Add to your MCP client (Claude Desktop, Claude Code, etc.):

```json
{
  "mcpServers": {
    "doc-intelligence": {
      "command": "uv",
      "args": ["run", "python", "-m", "src"],
      "cwd": "/path/to/nexla-mcp-doc-intelligence"
    }
  }
}
```

### Test

```bash
uv run pytest tests/ -v
```

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      MCP Client                              │
│               (Claude, ChatGPT, etc.)                        │
└─────────────────────────┬────────────────────────────────────┘
                          │ MCP Protocol (stdio)
┌─────────────────────────▼────────────────────────────────────┐
│                FastMCP Server (server.py)                     │
│                                                              │
│  query_documents  search_documents  list_documents           │
│  get_document_summary  ingest_documents                      │
└─────────────────────────┬────────────────────────────────────┘
                          │
┌─────────────────────────▼────────────────────────────────────┐
│                    Ingestion Pipeline                         │
│                                                              │
│  PDF ──▶ PyMuPDF ──▶ Chunker ──▶ Voyage ──▶ ChromaDB        │
│          (text +     (no overlap,  context-3   (cosine,      │
│          headers)     ~500 tok)    (contextualized) persistent)│
└──────────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────▼────────────────────────────────────┐
│                    Query Pipeline                             │
│                                                              │
│  Question ──▶ Voyage embed ──┬──▶ Vector search (top-20)     │
│              query            │                               │
│                               ├──▶ BM25 keyword search (top-20)│
│                               │                               │
│                               ▼                               │
│                          RRF Fusion ──▶ top-k chunks          │
│                               │                               │
│                               ▼                               │
│                     Gemini 2.5 Flash                          │
│                  (answer + [DocName, p.X] citations)          │
└──────────────────────────────────────────────────────────────┘
```

### Project Structure

```
src/
  server.py            - FastMCP entry point, tool registration
  config.py            - Pydantic settings, env vars
  models.py            - Shared data models (Chunk, QueryResult, etc.)
  ingestion/
    pdf_parser.py      - PyMuPDF text extraction with page tracking
    chunker.py         - Non-overlapping paragraph-boundary splitting
  retrieval/
    embeddings.py      - Voyage AI contextualized embeddings with retry
    vector_store.py    - ChromaDB + BM25 hybrid search with RRF
  qa/
    engine.py          - Gemini RAG synthesis with citation formatting
  tools/
    query_documents.py, search_documents.py, list_documents.py,
    get_document_summary.py, ingest_documents.py
```

### Why No Chunk Overlap

`voyage-context-3` receives all chunks from a document as an ordered list and produces context-aware embeddings for each chunk. Each chunk's embedding already captures its meaning within the full document, making overlap unnecessary and reducing total chunks by ~20%.

### Why Hybrid Search

Ground truth testing against the QA pairs bundled with the dataset revealed that pure vector search missed specific factual queries. The correct source document didn't appear in the top-20 results for questions like "What is the top-1 accuracy of the Oracle KGLM on birthdate prediction?" Semantic embeddings are great at conceptual similarity but miss keyword-specific matches buried in tables and figures.

Adding BM25 keyword search and merging results with Reciprocal Rank Fusion (RRF) fixed this. Validation results:


| Query                            | Vector Only   | Hybrid (Vector + BM25) |
| -------------------------------- | ------------- | ---------------------- |
| KGLM birthdate accuracy          | Not in top-20 | Rank #5                |
| Facebook aggression dataset size | Not in top-20 | Rank #2                |
| Google Translate gender bias     | Rank #4       | Rank #1                |
| Common Crawl GLUE accuracy       | Rank #1       | Rank #1                |


Evaluated on 50 randomly sampled ground truth QA pairs from the dataset: **98% hit rate** (correct source doc in top-8), 74% rank-1, average rank 1.5.

## MCP Tools

### `query_documents`

Ask a question and get a grounded answer with source citations.


| Parameter       | Type   | Required | Default  | Description                     |
| --------------- | ------ | -------- | -------- | ------------------------------- |
| `question`      | string | yes      | —        | The question to answer          |
| `document_name` | string | no       | all docs | Restrict to a specific document |
| `top_k`         | int    | no       | 8        | Chunks to retrieve              |


```
Ask query_documents: "How do pre-trained embeddings help low-resource translation?"
```

```json
{
  "answer": "Pre-trained word embeddings can be particularly effective in Neural Machine Translation (NMT) systems, especially in low-resource settings... [N18-2084.pdf, p.1, p.2]",
  "sources": [
    {"document": "N18-2084.pdf", "pages": [1, 2, 3, 4, 5, 6], "relevance_score": 0.8024}
  ],
  "chunks_used": 8
}
```

### `search_documents`

Retrieve raw chunks without LLM synthesis. For agents that want to reason over source material directly.


| Parameter       | Type   | Required | Default  | Description                     |
| --------------- | ------ | -------- | -------- | ------------------------------- |
| `query`         | string | yes      | —        | Search query                    |
| `document_name` | string | no       | all docs | Restrict to a specific document |
| `top_k`         | int    | no       | 8        | Chunks to retrieve              |


```
Use search_documents: "transformer attention mechanisms"
```

```json
[
  {
    "text": "We achieve this by introducing a cloze-style training objective where the model must predict the center word given lef...",
    "document": "D19-1539.pdf",
    "pages": [1],
    "relevance_score": 0.6744,
    "section_header": "Cloze-driven Pretraining of Self-attention Networks"
  }
]
```

### `list_documents`

List all ingested documents with metadata. No parameters.

```json
{
  "documents": [
    {"name": "P19-1598.pdf", "pages": 10, "chunks": 22, "ingested_at": "2026-03-14T17:58:08Z"}
  ],
  "total_documents": 229,
  "total_chunks": 24857
}
```

### `get_document_summary`

Generate a summary of a specific document. Cached after first generation.


| Parameter       | Type   | Required | Description                            |
| --------------- | ------ | -------- | -------------------------------------- |
| `document_name` | string | yes      | Exact filename (e.g. `"P19-1598.pdf"`) |


```json
{
  "document": "P19-1598.pdf",
  "summary": "This paper introduces the Knowledge Graph Language Model (KGLM), a neural language model designed to generate factually correct and fluent text by selecting and copying facts from an external knowledge graph...",
  "key_topics": ["Knowledge Graph Language Model (KGLM)", "Factual language generation", "External knowledge graphs", "Linked WikiText-2 dataset", "Out-of-vocabulary tokens", "Perplexity", "Factual completion"],
  "pages": 10
}
```

### `ingest_documents`

Ingest PDFs on demand. Skips already-indexed documents.


| Parameter   | Type   | Required | Default      | Description           |
| ----------- | ------ | -------- | ------------ | --------------------- |
| `directory` | string | no       | `docs/pdfs/` | Path to PDF directory |


```json
{
  "ingested": 5,
  "skipped": 224,
  "failed": 0,
  "errors": [],
  "total_chunks_created": 75
}
```

## Example Interactions

See [examples/interaction_log.md](examples/interaction_log.md) for full query-response examples with source citations, including ground truth validated queries and multi-document synthesis.

## Tech Stack


| Component       | Choice                       | Why                                                                               |
| --------------- | ---------------------------- | --------------------------------------------------------------------------------- |
| MCP Framework   | FastMCP 3.1                  | Decorator-based tool registration, built-in validation                            |
| PDF Parsing     | PyMuPDF                      | Fast extraction with font-size metadata for section headers                       |
| Embeddings      | Voyage AI `voyage-context-3` | Contextualized chunk embeddings, 14% better retrieval than text-embedding-3-large |
| Vector Store    | ChromaDB                     | Zero-infrastructure persistent storage, cosine similarity                         |
| Keyword Search  | rank-bm25                    | BM25 keyword matching for hybrid retrieval                                        |
| LLM             | Gemini 2.5 Flash             | Free tier (250 req/day), strong grounding                                         |
| Package Manager | uv                           | Fast dependency resolution                                                        |


## Vibe Coding

I used Claude Code as my primary development tool for this project. Here's how I approached it and what I learned.

### PRD-First

Before writing code, I wrote a detailed PRD covering architecture, data flow, chunking strategy, tool schemas, and implementation order. This gave Claude Code clear requirements to work against instead of improvising. The PRD went through iterative Q&A. I'd answer one design question at a time so we could converge on the right approach.

### Giving the AI Context

I set up `CLAUDE.md` for persistent project context (tech stack, module structure, constraints like "every answer MUST include source attribution") and `AGENTS.md` to define module boundaries and dependency direction so the AI wouldn't cross concerns.

I configured a [Context7](https://context7.com) MCP server so Claude Code could look up latest docs for FastMCP, Voyage AI, ChromaDB, and google-genai instead of relying on training data. This mattered because several libraries had recent API changes (FastMCP 3.1's tool API, Voyage's `contextualized_embed` endpoint, the new `google-genai` SDK replacing `google-generativeai`).

I added custom slash commands (`/test-query`, `/ingest`, `/evaluate`) for quick iteration without leaving the Claude Code environment.

### Build Process

Built module by module following the PRD's implementation order, committing after each phase: config/models → PDF parser + chunker → embeddings + vector store → QA engine → MCP tools + server → tests. Each module was tested before moving on.

### Where AI Excelled

toolsBoilerplate, wiring up SDK clients (Voyage, Gemini, ChromaDB), generating Pydantic models from my schemas, writing the test suite (65 tests across all modules), handling the mechanical parts of MCP tool registration. It also caught edge cases I hadn't specified, like handling PDFs in nested subdirectories, or converting ChromaDB's cosine distance to a similarity score.

### Where I Steered

I chose `voyage-context-3` over simpler embedding models specifically for its contextualized chunk embedding approach, where the model sees all chunks from a document together, which eliminates the need for chunk overlap. I designed the no-overlap chunking strategy around this capability. The AI wouldn't have known to do this on its own.

When large documents exceeded Voyage's 32K token limit, the AI's instinct was to lower the token limit globally from 32K to 10K. This "fixed" the error but degraded embedding quality for 65% of the corpus by splitting documents that didn't need splitting. I caught this and redirected to the right approach: keep the limit at 28K and add retry logic that only splits the specific documents that actually exceed the API limit.

I ran ground truth testing against the QA pairs from the dataset and found that pure semantic search missed specific factual queries. Correct documents weren't even in the top-20. I diagnosed the root cause (semantic embeddings match general concepts but miss keyword-specific terms in tables) and directed the addition of BM25 hybrid search with RRF fusion, which brought all 4 test queries into the top-8.

### Known Tradeoffs

- **Sequential ingestion:** Documents are embedded one at a time. Batching multiple docs per API call would reduce round trips but adds complexity around error handling when one doc in a batch fails. For a 229-doc corpus this takes ~100 minutes; for larger corpora, batching would be worth it.
- **Heuristic token estimation:** We estimate tokens as `len(text) // 3` since Voyage doesn't expose a tokenizer. This is conservative enough to avoid API errors but means some documents that would fit in the 32K window get unnecessarily split.
- **Large document splitting:** Documents exceeding Voyage's 32K token context window get split into sub-lists, which breaks the contextualized embedding advantage for those chunks. This affects ~30 of the 229 documents (mostly 100+ page financial reports).

### Overall Take

AI tooling works best when you give it clear constraints and architecture upfront. The PRD-first workflow meant Claude Code was implementing my design rather than making architectural decisions on its own. When I let it make infrastructure decisions without enough context (the token limit issue), it optimized for "make the error go away" rather than "preserve embedding quality." When I gave it clear constraints, it executed quickly and accurately.

This maps well to forward deployed engineering, where you need to quickly ship solutions but can't afford to let the AI make domain decisions without understanding the customer context. The pattern is: understand the problem, design the solution, then use AI to accelerate the implementation. The PRD is the forcing function that ensures you've done the thinking before the building starts.