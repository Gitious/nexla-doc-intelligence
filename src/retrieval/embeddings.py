import voyageai

from src.config import Settings
from src.models import Chunk


def _estimate_tokens(text: str) -> int:
    """Conservative token estimate: ~3 chars per token for academic text."""
    return len(text) // 3 + 1


def _batch_documents(
    doc_chunks: dict[str, list[Chunk]],
    max_tokens_per_call: int,
    max_tokens_per_doc: int,
) -> list[list[list[str]]]:
    """Group documents into batches respecting Voyage API limits.

    Each batch is a list of inner lists (one per document).
    Each call: max 1000 inner lists, max 120K total tokens.
    Each inner list: max 32K tokens.
    """
    batches: list[list[list[str]]] = []
    current_batch: list[list[str]] = []
    current_tokens = 0

    for doc_name, chunks in doc_chunks.items():
        doc_texts = [c.text for c in chunks]
        doc_tokens = sum(_estimate_tokens(t) for t in doc_texts)

        if doc_tokens > max_tokens_per_doc:
            # Split large docs into sub-lists at the token boundary
            sub_list: list[str] = []
            sub_tokens = 0
            for text in doc_texts:
                t = _estimate_tokens(text)
                if sub_tokens + t > max_tokens_per_doc and sub_list:
                    if current_tokens + sub_tokens > max_tokens_per_call:
                        batches.append(current_batch)
                        current_batch = []
                        current_tokens = 0
                    current_batch.append(sub_list)
                    current_tokens += sub_tokens
                    sub_list = []
                    sub_tokens = 0
                sub_list.append(text)
                sub_tokens += t
            if sub_list:
                if current_tokens + sub_tokens > max_tokens_per_call:
                    batches.append(current_batch)
                    current_batch = []
                    current_tokens = 0
                current_batch.append(sub_list)
                current_tokens += sub_tokens
            continue

        if current_tokens + doc_tokens > max_tokens_per_call:
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0

        current_batch.append(doc_texts)
        current_tokens += doc_tokens

    if current_batch:
        batches.append(current_batch)

    return [b for b in batches if b]


def embed_documents(
    doc_chunks: dict[str, list[Chunk]],
    settings: Settings,
) -> dict[str, list[list[float]]]:
    """Embed all documents using Voyage contextualized embeddings.

    Args:
        doc_chunks: {doc_name: [Chunk, ...]} — chunks grouped by document.
        settings: App settings with API key and model config.

    Returns:
        {doc_name: [[embedding], ...]} — embeddings in same order as input chunks.
    """
    client = voyageai.Client(api_key=settings.voyage_api_key)

    # Build ordered mapping: doc_name -> chunk texts
    ordered_docs = list(doc_chunks.keys())
    doc_texts = {name: [c.text for c in chunks] for name, chunks in doc_chunks.items()}

    batches = _batch_documents(
        doc_chunks,
        max_tokens_per_call=settings.embedding_batch_max_tokens,
        max_tokens_per_doc=settings.embedding_doc_max_tokens,
    )

    # Collect all embeddings, flattening batch results back to per-doc
    all_embeddings: list[list[list[float]]] = []  # per inner-list

    for batch in batches:
        response = client.contextualized_embed(
            inputs=batch,
            model=settings.embedding_model,
            input_type="document",
        )
        for result in response.results:
            all_embeddings.append(result.embeddings)

    # Map embeddings back to document names
    result: dict[str, list[list[float]]] = {}
    embed_idx = 0

    for doc_name in ordered_docs:
        num_chunks = len(doc_texts[doc_name])
        doc_embeds: list[list[float]] = []

        # A doc may have been split into multiple inner lists
        while len(doc_embeds) < num_chunks and embed_idx < len(all_embeddings):
            doc_embeds.extend(all_embeddings[embed_idx])
            embed_idx += 1

        result[doc_name] = doc_embeds[:num_chunks]

    return result


def embed_query(query: str, settings: Settings) -> list[float]:
    """Embed a single query using Voyage contextualized embeddings."""
    client = voyageai.Client(api_key=settings.voyage_api_key)
    response = client.contextualized_embed(
        inputs=[[query]],
        model=settings.embedding_model,
        input_type="query",
    )
    return response.results[0].embeddings[0]
