from src.config import Settings
from src.models import QueryResult
from src.qa.engine import answer_question
from src.retrieval.vector_store import VectorStore


def query_documents(
    question: str,
    store: VectorStore,
    settings: Settings,
    document_name: str | None = None,
    top_k: int = 8,
) -> QueryResult:
    """Ask a question across ingested documents and get a grounded answer with citations."""
    return answer_question(
        question=question,
        store=store,
        settings=settings,
        document_name=document_name,
        top_k=top_k,
    )
