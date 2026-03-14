import json
from unittest.mock import MagicMock, patch

from src.models import SearchResult, Source
from src.qa.engine import (
    _build_context,
    _extract_sources,
    answer_question,
    generate_summary,
)
from src.retrieval.vector_store import VectorStore
from src.config import Settings


def _make_search_results() -> list[SearchResult]:
    return [
        SearchResult(
            text="Chunk A text.",
            document="paper1.pdf",
            pages=[1, 2],
            relevance_score=0.92,
            section_header="Methods",
        ),
        SearchResult(
            text="Chunk B text.",
            document="paper2.pdf",
            pages=[5],
            relevance_score=0.85,
        ),
        SearchResult(
            text="Chunk C text.",
            document="paper1.pdf",
            pages=[3],
            relevance_score=0.80,
        ),
    ]


class TestBuildContext:
    def test_formats_excerpts(self):
        results = _make_search_results()
        ctx = _build_context(results)
        assert "[Excerpt 1]" in ctx
        assert "[Excerpt 2]" in ctx
        assert "Document: paper1.pdf" in ctx
        assert "Section: Methods" in ctx
        assert "Chunk A text." in ctx

    def test_no_section_header(self):
        results = [
            SearchResult(text="text", document="a.pdf", pages=[1], relevance_score=0.9),
        ]
        ctx = _build_context(results)
        assert "Section:" not in ctx


class TestExtractSources:
    def test_deduplicates_documents(self):
        results = _make_search_results()
        sources = _extract_sources(results)
        doc_names = [s.document for s in sources]
        assert len(doc_names) == 2  # paper1.pdf and paper2.pdf

    def test_merges_pages(self):
        results = _make_search_results()
        sources = _extract_sources(results)
        paper1 = next(s for s in sources if s.document == "paper1.pdf")
        assert sorted(paper1.pages) == [1, 2, 3]

    def test_takes_max_relevance(self):
        results = _make_search_results()
        sources = _extract_sources(results)
        paper1 = next(s for s in sources if s.document == "paper1.pdf")
        assert paper1.relevance_score == 0.92

    def test_sorted_by_relevance_desc(self):
        results = _make_search_results()
        sources = _extract_sources(results)
        scores = [s.relevance_score for s in sources]
        assert scores == sorted(scores, reverse=True)


class TestAnswerQuestion:
    @patch("src.qa.engine.embed_query")
    @patch("src.qa.engine._get_genai_client")
    def test_full_pipeline(self, mock_genai, mock_embed, populated_store, test_settings):
        mock_embed.return_value = [0.1] * 1024  # close to first chunk

        mock_response = MagicMock()
        mock_response.text = "The answer is 42 [test.pdf, p.1]."
        mock_genai.return_value.models.generate_content.return_value = mock_response

        result = answer_question("What is the answer?", populated_store, test_settings)

        assert "42" in result.answer
        assert result.chunks_used > 0
        assert len(result.sources) > 0
        mock_embed.assert_called_once()

    @patch("src.qa.engine.embed_query")
    def test_no_results_returns_fallback(self, mock_embed, vector_store, test_settings):
        mock_embed.return_value = [0.1] * 1024
        # Empty store — no results
        result = answer_question("anything", vector_store, test_settings)
        assert "could not find" in result.answer.lower()
        assert result.chunks_used == 0
        assert result.sources == []


class TestGenerateSummary:
    @patch("src.qa.engine._get_genai_client")
    def test_generates_and_caches(self, mock_genai, populated_store, test_settings):
        summary_json = json.dumps({
            "summary": "A paper about translation.",
            "key_topics": ["NMT", "low-resource"],
        })
        mock_response = MagicMock()
        mock_response.text = summary_json
        mock_genai.return_value.models.generate_content.return_value = mock_response

        result = generate_summary("test.pdf", populated_store, test_settings)

        assert result.document == "test.pdf"
        assert "translation" in result.summary
        assert "NMT" in result.key_topics

        # Should be cached now
        cached = populated_store.get_cached_summary("test.pdf")
        assert cached is not None

    @patch("src.qa.engine._get_genai_client")
    def test_returns_cached_on_second_call(self, mock_genai, populated_store, test_settings):
        # Pre-cache
        populated_store.cache_summary("test.pdf", json.dumps({
            "summary": "Cached summary.",
            "key_topics": ["cached"],
        }))

        result = generate_summary("test.pdf", populated_store, test_settings)

        assert result.summary == "Cached summary."
        # LLM should NOT have been called
        mock_genai.return_value.models.generate_content.assert_not_called()

    def test_raises_on_missing_doc(self, vector_store, test_settings):
        import pytest
        with pytest.raises(ValueError, match="not found"):
            generate_summary("nonexistent.pdf", vector_store, test_settings)
