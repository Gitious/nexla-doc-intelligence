import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from src.models import Chunk, DocumentInfo, SearchResult

logger = logging.getLogger(__name__)

COLLECTION_NAME = "documents"
META_COLLECTION_NAME = "document_metadata"
SUMMARY_COLLECTION_NAME = "document_summaries"

RRF_K = 60  # Reciprocal Rank Fusion constant


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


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

        # BM25 index — built lazily on first search
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._bm25_docs: list[str] = []
        self._bm25_metas: list[dict] = []
        self._bm25_chunk_count: int = 0

    def _ensure_bm25(self) -> None:
        """Build or rebuild BM25 index from ChromaDB chunks if needed."""
        current_count = self._collection.count()
        if self._bm25 is not None and self._bm25_chunk_count == current_count:
            return

        if current_count == 0:
            self._bm25 = None
            self._bm25_chunk_count = 0
            return

        logger.info(f"Building BM25 index over {current_count} chunks...")
        all_data = self._collection.get(include=["documents", "metadatas"])

        self._bm25_ids = all_data["ids"]
        self._bm25_docs = all_data["documents"]
        self._bm25_metas = all_data["metadatas"]

        tokenized = [_tokenize(doc) for doc in self._bm25_docs]
        self._bm25 = BM25Okapi(tokenized)
        self._bm25_chunk_count = current_count
        logger.info("BM25 index ready")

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

        # Invalidate BM25 cache so it rebuilds on next search
        self._bm25_chunk_count = 0

    def is_document_indexed(self, doc_name: str) -> bool:
        """Check if a document is already in the store."""
        result = self._meta_collection.get(ids=[doc_name])
        return len(result["ids"]) > 0

    def _search_vector(
        self,
        query_embedding: list[float],
        n: int,
        document_name: str | None,
    ) -> list[tuple[str, str, dict, float]]:
        """Vector cosine search. Returns list of (id, text, meta, score)."""
        where = {"doc_name": document_name} if document_name else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        if not results["ids"] or not results["ids"][0]:
            return []

        out: list[tuple[str, str, dict, float]] = []
        for i, doc_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i]
            score = 1.0 - (distance / 2.0)
            out.append((
                doc_id,
                results["documents"][0][i],
                results["metadatas"][0][i],
                score,
            ))
        return out

    def _search_bm25(
        self,
        query: str,
        n: int,
        document_name: str | None,
    ) -> list[tuple[str, str, dict, float]]:
        """BM25 keyword search. Returns list of (id, text, meta, score)."""
        self._ensure_bm25()
        if self._bm25 is None:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)

        # Pair indices with scores and sort descending
        scored = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

        out: list[tuple[str, str, dict, float]] = []
        for idx, score in scored:
            if score <= 0:
                break
            meta = self._bm25_metas[idx]
            if document_name and meta["doc_name"] != document_name:
                continue
            out.append((
                self._bm25_ids[idx],
                self._bm25_docs[idx],
                meta,
                float(score),
            ))
            if len(out) >= n:
                break

        return out

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 8,
        document_name: str | None = None,
        query_text: str | None = None,
    ) -> list[SearchResult]:
        """Hybrid search: vector cosine + BM25 keyword, fused with RRF.

        If query_text is provided, runs both searches and merges.
        Otherwise falls back to vector-only search.
        """
        fetch_n = max(top_k * 3, 20)

        vector_results = self._search_vector(query_embedding, fetch_n, document_name)

        if query_text and self._collection.count() > 0:
            bm25_results = self._search_bm25(query_text, fetch_n, document_name)
            merged = self._rrf_merge(vector_results, bm25_results, top_k)
        else:
            merged = vector_results[:top_k]

        # For BM25-only results (score=0.0), compute actual cosine similarity
        bm25_only_ids = [doc_id for doc_id, _, _, score in merged if score == 0.0]
        if bm25_only_ids:
            cosine_scores = self._compute_cosine_scores(bm25_only_ids, query_embedding)
            merged = [
                (doc_id, text, meta, cosine_scores.get(doc_id, score) if score == 0.0 else score)
                for doc_id, text, meta, score in merged
            ]

        search_results: list[SearchResult] = []
        for doc_id, text, meta, score in merged:
            page_numbers = [int(p) for p in meta["page_numbers"].split(",") if p]
            search_results.append(SearchResult(
                text=text,
                document=meta["doc_name"],
                pages=page_numbers,
                relevance_score=round(score, 4),
                section_header=meta["section_header"] or None,
            ))

        return search_results

    def _rrf_merge(
        self,
        vector_results: list[tuple[str, str, dict, float]],
        bm25_results: list[tuple[str, str, dict, float]],
        top_k: int,
    ) -> list[tuple[str, str, dict, float]]:
        """Reciprocal Rank Fusion: combine two ranked lists into one.

        Uses RRF scores for ranking but returns the original vector
        cosine similarity as the display score.
        """
        rrf_scores: dict[str, float] = {}
        chunk_data: dict[str, tuple[str, dict]] = {}
        vector_scores: dict[str, float] = {}

        for rank, (doc_id, text, meta, cosine_score) in enumerate(vector_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (RRF_K + rank + 1)
            chunk_data[doc_id] = (text, meta)
            vector_scores[doc_id] = cosine_score

        for rank, (doc_id, text, meta, _) in enumerate(bm25_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (RRF_K + rank + 1)
            if doc_id not in chunk_data:
                chunk_data[doc_id] = (text, meta)

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

        merged: list[tuple[str, str, dict, float]] = []
        for doc_id in sorted_ids[:top_k]:
            text, meta = chunk_data[doc_id]
            # Use original cosine score if available, otherwise 0.0 (BM25-only result)
            display_score = vector_scores.get(doc_id, 0.0)
            merged.append((doc_id, text, meta, display_score))

        return merged

    def _compute_cosine_scores(
        self,
        chunk_ids: list[str],
        query_embedding: list[float],
    ) -> dict[str, float]:
        """Compute cosine similarity for specific chunk IDs against a query."""
        result = self._collection.get(ids=chunk_ids, include=["embeddings"])
        scores: dict[str, float] = {}

        if not result["ids"] or result["embeddings"] is None:
            return scores

        for doc_id, embedding in zip(result["ids"], result["embeddings"]):
            # Cosine similarity: dot product of normalized vectors
            dot = sum(a * b for a, b in zip(query_embedding, embedding))
            mag_q = sum(a * a for a in query_embedding) ** 0.5
            mag_e = sum(a * a for a in embedding) ** 0.5
            if mag_q > 0 and mag_e > 0:
                scores[doc_id] = round(dot / (mag_q * mag_e), 4)

        return scores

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

        # Invalidate BM25 cache
        self._bm25_chunk_count = 0

    def total_chunks(self) -> int:
        return self._collection.count()

    def document_exists(self, doc_name: str) -> bool:
        """Check if a document name exists in the metadata collection."""
        return self.is_document_indexed(doc_name)
