from unittest.mock import MagicMock, patch

import voyageai.error

from src.config import Settings
from src.models import Chunk
from src.retrieval.embeddings import (
    _estimate_tokens,
    _split_texts,
    embed_documents,
    embed_query,
)


class TestEstimateTokens:
    def test_basic(self):
        assert _estimate_tokens("hello world") == 4  # 11 chars / 3 + 1
        assert _estimate_tokens("") == 1
        assert _estimate_tokens("a" * 99) == 34  # 99 / 3 + 1


class TestSplitTexts:
    def test_single_split(self):
        texts = ["aaa", "bbb", "ccc"]
        result = _split_texts(texts, max_tokens=1000)
        assert result == [["aaa", "bbb", "ccc"]]

    def test_multiple_splits(self):
        texts = ["x" * 90, "y" * 90, "z" * 90]  # each ~31 tokens
        result = _split_texts(texts, max_tokens=35)
        assert len(result) == 3
        assert result[0] == ["x" * 90]

    def test_empty(self):
        assert _split_texts([], max_tokens=100) == []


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
        call_kwargs = mock_client.contextualized_embed.call_args
        assert call_kwargs.kwargs["input_type"] == "document"

    def test_retries_on_token_error(self, test_settings: Settings):
        """When a doc exceeds 32K tokens, should retry with split."""
        chunks = {
            "big.pdf": [
                Chunk(text="x" * 100, doc_name="big.pdf", page_numbers=[1], chunk_index=0),
                Chunk(text="y" * 100, doc_name="big.pdf", page_numbers=[1], chunk_index=1),
            ],
        }

        mock_result_2 = MagicMock()
        mock_result_2.embeddings = [[0.1] * 1024, [0.2] * 1024]
        mock_ok_response = MagicMock()
        mock_ok_response.results = [mock_result_2]

        error = voyageai.error.InvalidRequestError(
            "The example at index 0 has too many tokens"
        )

        with patch("src.retrieval.embeddings.voyageai.Client") as MockClient:
            mock_client = MockClient.return_value
            # First call (full doc) fails, second call (split, both fit) succeeds
            mock_client.contextualized_embed.side_effect = [error, mock_ok_response]

            result = embed_documents(chunks, test_settings)

        assert "big.pdf" in result
        assert len(result["big.pdf"]) == 2
        assert mock_client.contextualized_embed.call_count == 2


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
