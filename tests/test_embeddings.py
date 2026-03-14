from unittest.mock import MagicMock, patch

from src.config import Settings
from src.models import Chunk
from src.retrieval.embeddings import (
    _batch_documents,
    _estimate_tokens,
    embed_documents,
    embed_query,
)


class TestEstimateTokens:
    def test_basic(self):
        assert _estimate_tokens("hello world") == 4  # 11 chars / 3 + 1
        assert _estimate_tokens("") == 1
        assert _estimate_tokens("a" * 99) == 34  # 99 / 3 + 1


class TestBatchDocuments:
    def _make_chunks(self, texts: list[str], doc_name: str = "doc.pdf") -> list[Chunk]:
        return [
            Chunk(text=t, doc_name=doc_name, page_numbers=[1], chunk_index=i)
            for i, t in enumerate(texts)
        ]

    def test_single_small_doc(self):
        chunks = {"doc.pdf": self._make_chunks(["hello", "world"])}
        batches = _batch_documents(chunks, max_tokens_per_call=1000, max_tokens_per_doc=500)
        assert len(batches) == 1
        assert len(batches[0]) == 1  # one inner list
        assert batches[0][0] == ["hello", "world"]

    def test_multiple_docs_single_batch(self):
        chunks = {
            "a.pdf": self._make_chunks(["aaa"], "a.pdf"),
            "b.pdf": self._make_chunks(["bbb"], "b.pdf"),
        }
        batches = _batch_documents(chunks, max_tokens_per_call=1000, max_tokens_per_doc=500)
        assert len(batches) == 1
        assert len(batches[0]) == 2

    def test_splits_across_batches_when_over_limit(self):
        # Each chunk ~34 tokens (100 chars / 3 + 1), max_tokens_per_call=40
        chunks = {
            "a.pdf": self._make_chunks(["x" * 100], "a.pdf"),
            "b.pdf": self._make_chunks(["y" * 100], "b.pdf"),
        }
        batches = _batch_documents(chunks, max_tokens_per_call=40, max_tokens_per_doc=500)
        # Filter out any empty batches from the splitting logic
        non_empty = [b for b in batches if b]
        assert len(non_empty) == 2

    def test_large_doc_split_into_sublists(self):
        # Doc with 3 chunks, each ~25 tokens, max_tokens_per_doc=30
        texts = ["x" * 100, "y" * 100, "z" * 100]
        chunks = {"big.pdf": self._make_chunks(texts, "big.pdf")}
        batches = _batch_documents(chunks, max_tokens_per_call=10000, max_tokens_per_doc=30)
        # Should split into multiple inner lists
        total_inner_lists = sum(len(b) for b in batches)
        assert total_inner_lists >= 2


class TestEmbedDocuments:
    def test_calls_voyage_api(self, test_settings: Settings):
        chunks = {
            "doc.pdf": [
                Chunk(text="hello", doc_name="doc.pdf", page_numbers=[1], chunk_index=0),
                Chunk(text="world", doc_name="doc.pdf", page_numbers=[1], chunk_index=1),
            ]
        }

        mock_result = MagicMock()
        mock_result.embeddings = [[0.1] * 1024, [0.2] * 1024]
        mock_response = MagicMock()
        mock_response.results = [mock_result]

        with patch("src.retrieval.embeddings.voyageai.Client") as MockClient:
            mock_client = MockClient.return_value
            mock_client.contextualized_embed.return_value = mock_response

            result = embed_documents(chunks, test_settings)

        assert "doc.pdf" in result
        assert len(result["doc.pdf"]) == 2
        mock_client.contextualized_embed.assert_called_once()
        call_kwargs = mock_client.contextualized_embed.call_args
        assert call_kwargs.kwargs["input_type"] == "document"


class TestEmbedQuery:
    def test_calls_voyage_api(self, test_settings: Settings):
        mock_result = MagicMock()
        mock_result.embeddings = [[0.5] * 1024]
        mock_response = MagicMock()
        mock_response.results = [mock_result]

        with patch("src.retrieval.embeddings.voyageai.Client") as MockClient:
            mock_client = MockClient.return_value
            mock_client.contextualized_embed.return_value = mock_response

            result = embed_query("test question", test_settings)

        assert len(result) == 1024
        call_kwargs = mock_client.contextualized_embed.call_args
        assert call_kwargs.kwargs["input_type"] == "query"
        assert call_kwargs.kwargs["inputs"] == [["test question"]]
