import logging
from pathlib import Path

from fastmcp import FastMCP

from src.config import get_settings
from src.models import (
    DocumentListResult,
    DocumentSummary,
    IngestionResult,
    QueryResult,
    SearchResult,
)
from src.retrieval.vector_store import VectorStore
from src.tools.get_document_summary import get_document_summary as _get_summary
from src.tools.ingest_documents import ingest_documents as _ingest
from src.tools.list_documents import list_documents as _list_docs
from src.tools.query_documents import query_documents as _query_docs
from src.tools.search_documents import search_documents as _search_docs

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

mcp = FastMCP("Document Intelligence")

# Initialize shared state at module level
_settings = get_settings()
_store = VectorStore(_settings.chroma_dir)


@mcp.tool
def query_documents(
    question: str,
    document_name: str | None = None,
    top_k: int = 8,
) -> dict:
    """Ask a question across all ingested documents. Returns a grounded answer
    with source citations indicating document name and page numbers.

    Args:
        question: The natural language question to answer.
        document_name: Optional — restrict search to a specific document.
        top_k: Number of chunks to retrieve (default 8).
    """
    result = _query_docs(question, _store, _settings, document_name, top_k)
    return result.model_dump()


@mcp.tool
def search_documents(
    query: str,
    document_name: str | None = None,
    top_k: int = 8,
) -> list[dict]:
    """Search for relevant document chunks without LLM synthesis.
    Returns raw chunks with relevance scores — useful for agents that
    want to do their own reasoning over the source material.

    Args:
        query: The search query.
        document_name: Optional — restrict search to a specific document.
        top_k: Number of chunks to retrieve (default 8).
    """
    results = _search_docs(query, _store, _settings, document_name, top_k)
    return [r.model_dump() for r in results]


@mcp.tool
def list_documents() -> dict:
    """List all documents currently ingested and available for querying.
    Returns document names, page counts, chunk counts, and ingestion timestamps."""
    result = _list_docs(_store)
    return result.model_dump()


@mcp.tool
def get_document_summary(document_name: str) -> dict:
    """Get a concise summary of a specific ingested document, including its
    key topics and structure. Summaries are cached after first generation.

    Args:
        document_name: The exact name of the document to summarize (e.g. 'paper.pdf').
    """
    result = _get_summary(document_name, _store, _settings)
    return result.model_dump()


@mcp.tool
def ingest_documents(directory: str | None = None) -> dict:
    """Ingest or re-ingest PDF documents from the configured directory.
    Skips documents that are already indexed unless they have been modified.

    Args:
        directory: Optional path to PDF directory (defaults to configured DOCS_DIR).
    """
    dir_path = Path(directory) if directory else None
    result = _ingest(_store, _settings, dir_path)
    return result.model_dump()


def _auto_ingest() -> None:
    """Run ingestion at startup if the docs directory exists."""
    if _settings.docs_dir.exists() and any(_settings.docs_dir.rglob("*.pdf")):
        logger.info(f"Auto-ingesting PDFs from {_settings.docs_dir}")
        result = _ingest(_store, _settings)
        logger.info(
            f"Ingestion complete: {result.ingested} new, "
            f"{result.skipped} skipped, {result.failed} failed"
        )


if __name__ == "__main__":
    _auto_ingest()
    mcp.run()
