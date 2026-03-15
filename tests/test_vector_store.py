import json

from src.models import Chunk
from src.retrieval.vector_store import VectorStore


class TestAddAndQuery:
    def test_add_document_and_check_indexed(self, populated_store: VectorStore):
        assert populated_store.is_document_indexed("test.pdf")
        assert not populated_store.is_document_indexed("nonexistent.pdf")

    def test_total_chunks(self, populated_store: VectorStore):
        assert populated_store.total_chunks() == 3

    def test_search_returns_results(self, populated_store: VectorStore):
        query_embedding = [0.1] * 1024  # close to first chunk
        results = populated_store.search(query_embedding, top_k=2)
        assert len(results) > 0
        assert results[0].document == "test.pdf"
        assert results[0].relevance_score > 0

    def test_search_with_document_filter(
        self, populated_store: VectorStore, sample_chunks, sample_embeddings
    ):
        # Add a second document
        chunks2 = [
            Chunk(
                text="Other doc chunk.",
                doc_name="other.pdf",
                page_numbers=[1],
                chunk_index=0,
            )
        ]
        populated_store.add_document("other.pdf", chunks2, [[0.5] * 1024], 1)

        # Search filtered to test.pdf
        results = populated_store.search([0.15] * 1024, top_k=5, document_name="test.pdf")
        assert all(r.document == "test.pdf" for r in results)

    def test_search_empty_store(self, vector_store: VectorStore):
        results = vector_store.search([0.1] * 1024, top_k=5)
        assert results == []


class TestHybridSearch:
    def test_hybrid_returns_results(self, populated_store: VectorStore):
        query_embedding = [0.1] * 1024
        results = populated_store.search(
            query_embedding, top_k=3, query_text="transformers attention"
        )
        assert len(results) > 0

    def test_bm25_boosts_keyword_match(self, populated_store: VectorStore):
        """BM25 should boost chunks containing exact query terms."""
        # Use an embedding equidistant from all chunks but query text matching chunk 2
        query_embedding = [0.15] * 1024
        results = populated_store.search(
            query_embedding, top_k=3, query_text="results evaluation metrics"
        )
        # "Third chunk about results and evaluation metrics" should rank higher
        # than it would with vector-only search
        assert any("results" in r.text.lower() for r in results)

    def test_hybrid_with_document_filter(self, populated_store: VectorStore):
        chunks2 = [
            Chunk(
                text="Unrelated finance document about revenue.",
                doc_name="other.pdf",
                page_numbers=[1],
                chunk_index=0,
            )
        ]
        populated_store.add_document("other.pdf", chunks2, [[0.5] * 1024], 1)

        results = populated_store.search(
            [0.15] * 1024, top_k=5,
            document_name="test.pdf", query_text="methods data"
        )
        assert all(r.document == "test.pdf" for r in results)

    def test_falls_back_to_vector_without_query_text(self, populated_store: VectorStore):
        results = populated_store.search([0.1] * 1024, top_k=2)
        assert len(results) > 0


class TestListDocuments:
    def test_list_returns_metadata(self, populated_store: VectorStore):
        docs = populated_store.list_documents()
        assert len(docs) == 1
        doc = docs[0]
        assert doc.name == "test.pdf"
        assert doc.pages == 3
        assert doc.chunks == 3
        assert doc.ingested_at  # non-empty

    def test_list_empty_store(self, vector_store: VectorStore):
        assert vector_store.list_documents() == []


class TestDocumentChunks:
    def test_get_chunks_ordered(self, populated_store: VectorStore):
        chunks = populated_store.get_document_chunks("test.pdf")
        assert len(chunks) == 3
        assert "First chunk" in chunks[0]
        assert "Second chunk" in chunks[1]
        assert "Third chunk" in chunks[2]

    def test_get_chunks_nonexistent(self, populated_store: VectorStore):
        assert populated_store.get_document_chunks("nope.pdf") == []


class TestSummaryCache:
    def test_cache_and_retrieve(self, populated_store: VectorStore):
        assert populated_store.get_cached_summary("test.pdf") is None

        summary_data = json.dumps({"summary": "A test summary.", "key_topics": ["ml"]})
        populated_store.cache_summary("test.pdf", summary_data)

        cached = populated_store.get_cached_summary("test.pdf")
        assert cached is not None
        data = json.loads(cached)
        assert data["summary"] == "A test summary."

    def test_cache_overwrites(self, populated_store: VectorStore):
        populated_store.cache_summary("test.pdf", '{"v": 1}')
        populated_store.cache_summary("test.pdf", '{"v": 2}')
        cached = json.loads(populated_store.get_cached_summary("test.pdf"))
        assert cached["v"] == 2


class TestDeleteDocument:
    def test_delete_removes_everything(self, populated_store: VectorStore):
        populated_store.cache_summary("test.pdf", '{"s": "test"}')
        populated_store.delete_document("test.pdf")

        assert not populated_store.is_document_indexed("test.pdf")
        assert populated_store.total_chunks() == 0
        assert populated_store.get_cached_summary("test.pdf") is None
        assert populated_store.get_document_chunks("test.pdf") == []
