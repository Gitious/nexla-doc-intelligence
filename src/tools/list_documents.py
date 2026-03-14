from src.models import DocumentListResult
from src.retrieval.vector_store import VectorStore


def list_documents(store: VectorStore) -> DocumentListResult:
    """List all documents currently ingested and available for querying."""
    docs = store.list_documents()
    return DocumentListResult(
        documents=docs,
        total_documents=len(docs),
        total_chunks=store.total_chunks(),
    )
