import json
import re

from google import genai
from google.genai import types

from src.config import Settings
from src.models import DocumentSummary, QueryResult, SearchResult, Source
from src.retrieval.embeddings import embed_query
from src.retrieval.vector_store import VectorStore


QA_SYSTEM_PROMPT = """You are a research assistant answering questions based ONLY on the provided document excerpts.

Rules:
1. Answer based ONLY on the provided context. Never use outside knowledge.
2. Cite every claim using [DocName, p.X] format inline.
3. If information comes from multiple documents, cite each separately.
4. If you cannot answer from the provided context, say: "I could not find relevant information in the ingested documents."
5. Be concise but thorough. Group information by theme when synthesizing across documents.
6. When citing, use the exact document name and page number(s) from the metadata."""

SUMMARY_SYSTEM_PROMPT = """You are a research assistant. Given all the text chunks from a single document, produce a structured summary.

Return a JSON object with exactly these fields:
- "summary": A 2-4 sentence summary of the document's main contribution and findings.
- "key_topics": A list of 3-7 key topics/themes as short strings.

Return ONLY valid JSON, no markdown formatting or extra text."""


def _build_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks as context for the LLM."""
    context_parts: list[str] = []
    for i, r in enumerate(results, 1):
        pages_str = ", ".join(f"p.{p}" for p in r.pages)
        header = f" | Section: {r.section_header}" if r.section_header else ""
        context_parts.append(
            f"[Excerpt {i}] Document: {r.document} | Pages: {pages_str}{header}\n"
            f"{r.text}"
        )
    return "\n\n---\n\n".join(context_parts)


def _extract_sources(results: list[SearchResult]) -> list[Source]:
    """Deduplicate and aggregate sources from search results."""
    doc_sources: dict[str, Source] = {}
    for r in results:
        if r.document in doc_sources:
            existing = doc_sources[r.document]
            merged_pages = sorted(set(existing.pages + r.pages))
            doc_sources[r.document] = Source(
                document=r.document,
                pages=merged_pages,
                relevance_score=max(existing.relevance_score, r.relevance_score),
            )
        else:
            doc_sources[r.document] = Source(
                document=r.document,
                pages=sorted(set(r.pages)),
                relevance_score=r.relevance_score,
            )
    return sorted(doc_sources.values(), key=lambda s: s.relevance_score, reverse=True)


def _get_genai_client(settings: Settings) -> genai.Client:
    return genai.Client(api_key=settings.google_api_key)


def answer_question(
    question: str,
    store: VectorStore,
    settings: Settings,
    document_name: str | None = None,
    top_k: int | None = None,
) -> QueryResult:
    """Full RAG pipeline: embed query -> retrieve chunks -> LLM synthesis."""
    k = top_k or settings.default_top_k

    # Retrieve
    query_embedding = embed_query(question, settings)
    results = store.search(query_embedding, top_k=k, document_name=document_name, query_text=question)

    if not results:
        return QueryResult(
            answer="I could not find relevant information in the ingested documents.",
            sources=[],
            chunks_used=0,
        )

    # Build prompt
    context = _build_context(results)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    # Generate answer
    client = _get_genai_client(settings)
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=QA_SYSTEM_PROMPT,
            max_output_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
        ),
    )

    answer = response.text or "The model returned an empty response."
    sources = _extract_sources(results)

    return QueryResult(
        answer=answer,
        sources=sources,
        chunks_used=len(results),
    )


def generate_summary(
    doc_name: str,
    store: VectorStore,
    settings: Settings,
) -> DocumentSummary:
    """Generate or retrieve a cached summary for a document."""
    # Check cache first
    cached = store.get_cached_summary(doc_name)
    if cached:
        data = json.loads(cached)
        docs = store.list_documents()
        page_count = next((d.pages for d in docs if d.name == doc_name), 0)
        return DocumentSummary(
            document=doc_name,
            summary=data["summary"],
            key_topics=data["key_topics"],
            pages=page_count,
        )

    # Get all chunks for the document
    chunk_texts = store.get_document_chunks(doc_name)
    if not chunk_texts:
        raise ValueError(f"Document '{doc_name}' not found in the index.")

    # Build prompt with all chunks
    combined = "\n\n---\n\n".join(chunk_texts)
    user_prompt = f"Document: {doc_name}\n\nFull text (in chunks):\n{combined}"

    client = _get_genai_client(settings)
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SUMMARY_SYSTEM_PROMPT,
            max_output_tokens=1024,
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    raw = response.text or "{}"
    # Strip markdown code fences if present
    raw = re.sub(r"^```json\s*", "", raw.strip())
    raw = re.sub(r"\s*```$", "", raw.strip())

    data = json.loads(raw)

    # Cache the summary
    store.cache_summary(doc_name, json.dumps(data))

    docs = store.list_documents()
    page_count = next((d.pages for d in docs if d.name == doc_name), 0)

    return DocumentSummary(
        document=doc_name,
        summary=data.get("summary", ""),
        key_topics=data.get("key_topics", []),
        pages=page_count,
    )
