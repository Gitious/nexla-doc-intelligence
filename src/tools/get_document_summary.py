from src.config import Settings
from src.models import DocumentSummary
from src.qa.engine import generate_summary
from src.retrieval.vector_store import VectorStore


def get_document_summary(
    document_name: str,
    store: VectorStore,
    settings: Settings,
) -> DocumentSummary:
    """Get a concise summary of a specific ingested document.

    Summaries are cached after first generation to avoid
    burning LLM rate limits on repeated requests.
    """
    if not store.document_exists(document_name):
        available = [d.name for d in store.list_documents()]
        raise ValueError(
            f"Document '{document_name}' not found. "
            f"Available documents: {', '.join(available) or 'none'}"
        )
    return generate_summary(document_name, store, settings)
