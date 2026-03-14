from pathlib import Path
from unittest.mock import MagicMock, patch

from src.config import Settings
from src.models import Chunk
from src.retrieval.vector_store import VectorStore
from src.tools.list_documents import list_documents
from src.tools.get_document_summary import get_document_summary
from src.tools.ingest_documents import ingest_documents


class TestListDocuments:
    def test_empty_store(self, vector_store: VectorStore):
        result = list_documents(vector_store)
        assert result.total_documents == 0
        assert result.total_chunks == 0
        assert result.documents == []

    def test_with_documents(self, populated_store: VectorStore):
        result = list_documents(populated_store)
        assert result.total_documents == 1
        assert result.total_chunks == 3
        assert result.documents[0].name == "test.pdf"


class TestGetDocumentSummary:
    def test_raises_on_nonexistent(self, populated_store, test_settings):
        import pytest
        with pytest.raises(ValueError, match="not found"):
            get_document_summary("nope.pdf", populated_store, test_settings)

    @patch("src.tools.get_document_summary.generate_summary")
    def test_delegates_to_engine(self, mock_gen, populated_store, test_settings):
        from src.models import DocumentSummary
        mock_gen.return_value = DocumentSummary(
            document="test.pdf", summary="test", key_topics=["a"], pages=3
        )
        result = get_document_summary("test.pdf", populated_store, test_settings)
        assert result.document == "test.pdf"
        mock_gen.assert_called_once()


class TestIngestDocuments:
    def test_missing_directory(self, vector_store, test_settings):
        result = ingest_documents(vector_store, test_settings, Path("/nonexistent"))
        assert result.ingested == 0
        assert len(result.errors) > 0

    def test_empty_directory(self, vector_store, test_settings, tmp_path):
        result = ingest_documents(vector_store, test_settings, tmp_path)
        assert result.ingested == 0
        assert "No PDF" in result.errors[0]

    @patch("src.tools.ingest_documents.embed_documents")
    def test_ingests_pdf(self, mock_embed, vector_store, test_settings, fixtures_dir):
        # Return correct number of embeddings matching chunk count
        def fake_embed(doc_chunks, settings):
            return {name: [[0.1] * 1024] * len(chunks) for name, chunks in doc_chunks.items()}
        mock_embed.side_effect = fake_embed

        result = ingest_documents(vector_store, test_settings, fixtures_dir)

        assert result.ingested == 1
        assert result.failed == 0
        assert result.total_chunks_created > 0
        assert vector_store.is_document_indexed("sample_paper.pdf")

    @patch("src.tools.ingest_documents.embed_documents")
    def test_skips_already_indexed(self, mock_embed, vector_store, test_settings, fixtures_dir):
        def fake_embed(doc_chunks, settings):
            return {name: [[0.1] * 1024] * len(chunks) for name, chunks in doc_chunks.items()}
        mock_embed.side_effect = fake_embed

        # First ingestion
        ingest_documents(vector_store, test_settings, fixtures_dir)
        # Second ingestion — should skip
        result = ingest_documents(vector_store, test_settings, fixtures_dir)
        assert result.ingested == 0
        assert result.skipped == 1
