import logging
from pathlib import Path

from src.config import Settings
from src.ingestion.chunker import chunk_document
from src.ingestion.pdf_parser import parse_pdf
from src.models import IngestionResult
from src.retrieval.embeddings import embed_documents
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


def ingest_documents(
    store: VectorStore,
    settings: Settings,
    directory: Path | None = None,
) -> IngestionResult:
    """Ingest or re-ingest PDF documents from a directory.

    Skips documents already indexed. Processes each PDF: parse, chunk,
    embed via Voyage contextualized embeddings, store in ChromaDB.
    """
    docs_dir = directory or settings.docs_dir
    if not docs_dir.exists():
        return IngestionResult(
            ingested=0, skipped=0, failed=0,
            errors=[f"Directory not found: {docs_dir}"],
            total_chunks_created=0,
        )

    pdf_paths = sorted(docs_dir.glob("*.pdf"))
    if not pdf_paths:
        return IngestionResult(
            ingested=0, skipped=0, failed=0,
            errors=[f"No PDF files found in {docs_dir}"],
            total_chunks_created=0,
        )

    ingested = 0
    skipped = 0
    failed = 0
    errors: list[str] = []
    total_chunks = 0

    for pdf_path in pdf_paths:
        doc_name = pdf_path.name

        # Skip already-indexed documents
        if store.is_document_indexed(doc_name):
            skipped += 1
            continue

        try:
            # Parse
            pages = parse_pdf(pdf_path)
            if not pages:
                errors.append(f"{doc_name}: no extractable text")
                failed += 1
                continue

            # Chunk
            chunks = chunk_document(doc_name, pages, settings.chunk_size)
            if not chunks:
                errors.append(f"{doc_name}: no chunks produced")
                failed += 1
                continue

            # Embed
            doc_embeddings = embed_documents(
                {doc_name: chunks},
                settings,
            )
            embeddings = doc_embeddings[doc_name]

            # Store
            store.add_document(
                doc_name=doc_name,
                chunks=chunks,
                embeddings=embeddings,
                page_count=len(pages),
            )

            ingested += 1
            total_chunks += len(chunks)
            logger.info(f"Ingested {doc_name}: {len(pages)} pages, {len(chunks)} chunks")

        except (OSError, ValueError, KeyError) as e:
            errors.append(f"{doc_name}: {e}")
            failed += 1

    return IngestionResult(
        ingested=ingested,
        skipped=skipped,
        failed=failed,
        errors=errors,
        total_chunks_created=total_chunks,
    )
