from datetime import datetime, timezone
from pathlib import Path

import chromadb

from src.models import Chunk, DocumentInfo, SearchResult


COLLECTION_NAME = "documents"
META_COLLECTION_NAME = "document_metadata"
SUMMARY_COLLECTION_NAME = "document_summaries"


class VectorStore:
    def __init__(self, chroma_dir: Path):
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._meta_collection = self._client.get_or_create_collection(
            name=META_COLLECTION_NAME,
        )
        self._summary_collection = self._client.get_or_create_collection(
            name=SUMMARY_COLLECTION_NAME,
        )

    def add_document(
        self,
        doc_name: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        page_count: int,
    ) -> None:
        """Store chunks and embeddings for a document, plus document-level metadata."""
        ids = [f"{doc_name}::chunk_{c.chunk_index}" for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "doc_name": c.doc_name,
                "chunk_index": c.chunk_index,
                "page_numbers": ",".join(str(p) for p in c.page_numbers),
                "section_header": c.section_header or "",
            }
            for c in chunks
        ]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        # Store document-level metadata
        self._meta_collection.upsert(
            ids=[doc_name],
            documents=[doc_name],
            metadatas=[{
                "doc_name": doc_name,
                "page_count": page_count,
                "chunk_count": len(chunks),
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }],
        )

    def is_document_indexed(self, doc_name: str) -> bool:
        """Check if a document is already in the store."""
        result = self._meta_collection.get(ids=[doc_name])
        return len(result["ids"]) > 0

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 8,
        document_name: str | None = None,
    ) -> list[SearchResult]:
        """Find the top-k most similar chunks to a query embedding."""
        where = {"doc_name": document_name} if document_name else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        search_results: list[SearchResult] = []
        if not results["ids"] or not results["ids"][0]:
            return search_results

        for i, doc_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score: 1 - (distance / 2)
            score = 1.0 - (distance / 2.0)

            page_numbers = [int(p) for p in meta["page_numbers"].split(",") if p]

            search_results.append(SearchResult(
                text=results["documents"][0][i],
                document=meta["doc_name"],
                pages=page_numbers,
                relevance_score=round(score, 4),
                section_header=meta["section_header"] or None,
            ))

        return search_results

    def list_documents(self) -> list[DocumentInfo]:
        """List all indexed documents with metadata."""
        result = self._meta_collection.get(include=["metadatas"])
        docs: list[DocumentInfo] = []

        for i, doc_id in enumerate(result["ids"]):
            meta = result["metadatas"][i]
            docs.append(DocumentInfo(
                name=meta["doc_name"],
                pages=meta["page_count"],
                chunks=meta["chunk_count"],
                ingested_at=meta["ingested_at"],
            ))

        return sorted(docs, key=lambda d: d.name)

    def get_document_chunks(self, doc_name: str) -> list[str]:
        """Get all chunk texts for a document, ordered by chunk index."""
        results = self._collection.get(
            where={"doc_name": doc_name},
            include=["documents", "metadatas"],
        )

        if not results["ids"]:
            return []

        # Sort by chunk_index
        paired = list(zip(results["documents"], results["metadatas"]))
        paired.sort(key=lambda x: x[1]["chunk_index"])
        return [text for text, _ in paired]

    def get_cached_summary(self, doc_name: str) -> str | None:
        """Retrieve a cached summary for a document, if it exists."""
        result = self._summary_collection.get(ids=[doc_name])
        if result["ids"] and result["documents"]:
            return result["documents"][0]
        return None

    def cache_summary(self, doc_name: str, summary_json: str) -> None:
        """Store a generated summary for future retrieval."""
        self._summary_collection.upsert(
            ids=[doc_name],
            documents=[summary_json],
        )

    def delete_document(self, doc_name: str) -> None:
        """Remove a document and all its chunks from the store."""
        # Delete chunks
        chunk_results = self._collection.get(where={"doc_name": doc_name})
        if chunk_results["ids"]:
            self._collection.delete(ids=chunk_results["ids"])

        # Delete metadata
        self._meta_collection.delete(ids=[doc_name])

        # Delete cached summary
        try:
            self._summary_collection.delete(ids=[doc_name])
        except ValueError:
            pass

    def total_chunks(self) -> int:
        return self._collection.count()

    def document_exists(self, doc_name: str) -> bool:
        """Check if a document name exists in the metadata collection."""
        return self.is_document_indexed(doc_name)
