from src.config import Settings
from src.models import SearchResult
from src.retrieval.embeddings import embed_query
from src.retrieval.vector_store import VectorStore


def search_documents(
    query: str,
    store: VectorStore,
    settings: Settings,
    document_name: str | None = None,
    top_k: int = 8,
) -> list[SearchResult]:
    """Search for relevant document chunks without LLM synthesis.

    Returns raw chunks with relevance scores for agents that want
    to do their own reasoning over the results.
    """
    query_embedding = embed_query(query, settings)
    return store.search(
        query_embedding=query_embedding,
        top_k=top_k,
        document_name=document_name,
        query_text=query,
    )
