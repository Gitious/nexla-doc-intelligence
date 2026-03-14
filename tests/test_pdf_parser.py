from pathlib import Path

from src.ingestion.pdf_parser import parse_pdf, parse_pdf_directory


class TestParsePdf:
    def test_extracts_all_pages(self, sample_pdf_path: Path):
        pages = parse_pdf(sample_pdf_path)
        assert len(pages) == 3

    def test_page_numbers_are_1_indexed(self, sample_pdf_path: Path):
        pages = parse_pdf(sample_pdf_path)
        assert [p.page_number for p in pages] == [1, 2, 3]

    def test_pages_contain_text(self, sample_pdf_path: Path):
        pages = parse_pdf(sample_pdf_path)
        for page in pages:
            assert len(page.text) > 100

    def test_page1_has_title_and_abstract(self, sample_pdf_path: Path):
        pages = parse_pdf(sample_pdf_path)
        assert "Transformer-Based" in pages[0].text
        assert "Abstract" in pages[0].section_headers

    def test_page2_has_methods_header(self, sample_pdf_path: Path):
        pages = parse_pdf(sample_pdf_path)
        assert "Methods" in pages[1].section_headers

    def test_page3_has_results_and_conclusion(self, sample_pdf_path: Path):
        pages = parse_pdf(sample_pdf_path)
        headers = pages[2].section_headers
        assert "Results" in headers
        assert "Conclusion" in headers

    def test_detects_large_font_headers(self, sample_pdf_path: Path):
        pages = parse_pdf(sample_pdf_path)
        # Title is 16pt — should be detected
        assert any(
            "Transformer" in h for h in pages[0].section_headers
        )


class TestParsePdfDirectory:
    def test_finds_pdfs_in_directory(self, fixtures_dir: Path):
        results = parse_pdf_directory(fixtures_dir)
        assert "sample_paper.pdf" in results
        assert len(results["sample_paper.pdf"]) == 3

    def test_raises_on_missing_directory(self):
        with pytest.raises(FileNotFoundError):
            parse_pdf_directory(Path("/nonexistent/path"))

    def test_returns_empty_for_no_pdfs(self, tmp_path: Path):
        results = parse_pdf_directory(tmp_path)
        assert results == {}


import pytest
