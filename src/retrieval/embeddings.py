import logging
import re

import voyageai
import voyageai.error

from src.config import Settings
from src.models import Chunk

logger = logging.getLogger(__name__)

API_TIMEOUT = 60  # seconds


def _estimate_tokens(text: str) -> int:
    """Conservative token estimate: ~3 chars per token for academic text."""
    return len(text) // 3 + 1


def _split_texts(texts: list[str], max_tokens: int) -> list[list[str]]:
    """Split a list of chunk texts into sub-lists under max_tokens each."""
    sub_lists: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0

    for text in texts:
        t = _estimate_tokens(text)
        if current_tokens + t > max_tokens and current:
            sub_lists.append(current)
            current = []
            current_tokens = 0
        current.append(text)
        current_tokens += t

    if current:
        sub_lists.append(current)
    return sub_lists


def embed_single_doc(
    client: voyageai.Client,
    texts: list[str],
    settings: Settings,
) -> list[list[float]]:
    """Embed one document's chunks. Tries full doc first, splits on token error."""
    try:
        response = client.contextualized_embed(
            inputs=[texts],
            model=settings.embedding_model,
            input_type="document",
                    )
        return response.results[0].embeddings
    except voyageai.error.InvalidRequestError as e:
        if "too many tokens" not in str(e).lower():
            raise
        logger.warning(f"Doc too large ({len(texts)} chunks), splitting")

    # Split into sub-lists and embed each
    sub_lists = _split_texts(texts, settings.embedding_doc_max_tokens)
    all_embeddings: list[list[float]] = []

    for sub_list in sub_lists:
        try:
            response = client.contextualized_embed(
                inputs=[sub_list],
                model=settings.embedding_model,
                input_type="document",
                            )
            all_embeddings.extend(response.results[0].embeddings)
        except voyageai.error.InvalidRequestError:
            # Still too large — halve
            mid = len(sub_list) // 2
            for half in [sub_list[:mid], sub_list[mid:]]:
                if not half:
                    continue
                response = client.contextualized_embed(
                    inputs=[half],
                    model=settings.embedding_model,
                    input_type="document",
                                    )
                all_embeddings.extend(response.results[0].embeddings)

    return all_embeddings


def embed_documents(
    doc_chunks: dict[str, list[Chunk]],
    settings: Settings,
) -> dict[str, list[list[float]]]:
    """Embed documents one at a time with retry logic for oversized docs."""
    client = voyageai.Client(api_key=settings.voyage_api_key, max_retries=3, timeout=API_TIMEOUT)
    result: dict[str, list[list[float]]] = {}

    for doc_name, chunks in doc_chunks.items():
        texts = [c.text for c in chunks]
        result[doc_name] = embed_single_doc(client, texts, settings)

    return result


def embed_query(query: str, settings: Settings) -> list[float]:
    """Embed a single query using Voyage contextualized embeddings."""
    client = voyageai.Client(api_key=settings.voyage_api_key, max_retries=3, timeout=API_TIMEOUT)
    response = client.contextualized_embed(
        inputs=[[query]],
        model=settings.embedding_model,
        input_type="query",
            )
    return response.results[0].embeddings[0]
