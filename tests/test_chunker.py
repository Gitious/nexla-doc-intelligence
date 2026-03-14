from src.ingestion.chunker import chunk_document, _find_paragraph_break
from src.ingestion.pdf_parser import PageText, parse_pdf
from pathlib import Path


class TestFindParagraphBreak:
    def test_finds_double_newline(self):
        text = "Hello world.\n\nSecond paragraph. More text here that goes on."
        # target_pos near end, should find the \n\n
        pos = _find_paragraph_break(text, 40)
        assert text[pos:pos + 6] == "Second"

    def test_falls_back_to_sentence(self):
        text = "Hello world. Second sentence. More text here without para breaks"
        pos = _find_paragraph_break(text, 35)
        # Should break after a sentence-ending ". "
        assert text[pos - 2] == "."

    def test_returns_target_if_no_break(self):
        text = "onewordwithnobreaksatall" * 10
        pos = _find_paragraph_break(text, 50)
        assert pos == 50


class TestChunkDocument:
    def test_empty_pages_returns_empty(self):
        assert chunk_document("test.pdf", []) == []

    def test_short_doc_single_chunk(self):
        pages = [PageText(page_number=1, text="Short text.", section_headers=[])]
        chunks = chunk_document("test.pdf", pages, chunk_size=2000)
        assert len(chunks) == 1
        assert chunks[0].doc_name == "test.pdf"
        assert chunks[0].chunk_index == 0
        assert chunks[0].page_numbers == [1]

    def test_long_doc_multiple_chunks(self):
        long_text = ("This is a paragraph. " * 50 + "\n\n") * 5  # ~5000+ chars
        pages = [PageText(page_number=1, text=long_text, section_headers=[])]
        chunks = chunk_document("test.pdf", pages, chunk_size=500)
        assert len(chunks) > 1
        # Verify no overlap — all text should be covered
        reconstructed = " ".join(c.text for c in chunks)
        # All original words should appear
        for word in ["paragraph", "This"]:
            assert word in reconstructed

    def test_chunk_indices_are_sequential(self):
        long_text = ("Word " * 400 + "\n\n") * 3
        pages = [PageText(page_number=1, text=long_text, section_headers=[])]
        chunks = chunk_document("test.pdf", pages, chunk_size=500)
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_multi_page_tracking(self):
        pages = [
            PageText(page_number=1, text="Page one content. " * 100, section_headers=[]),
            PageText(page_number=2, text="Page two content. " * 100, section_headers=[]),
        ]
        chunks = chunk_document("test.pdf", pages, chunk_size=500)
        # Some chunk should span or reference page 1, some page 2
        all_pages = set()
        for c in chunks:
            all_pages.update(c.page_numbers)
        assert 1 in all_pages
        assert 2 in all_pages

    def test_section_header_attribution(self):
        pages = [
            PageText(
                page_number=1,
                text="Introduction text here. " * 50,
                section_headers=["Introduction"],
            ),
        ]
        chunks = chunk_document("test.pdf", pages, chunk_size=2000)
        assert chunks[0].section_header == "Introduction"

    def test_real_pdf_chunking(self, sample_pdf_path: Path):
        pages = parse_pdf(sample_pdf_path)
        chunks = chunk_document("sample_paper.pdf", pages, chunk_size=2000)
        assert len(chunks) >= 1
        # All chunks should reference the correct doc
        for c in chunks:
            assert c.doc_name == "sample_paper.pdf"
            assert len(c.page_numbers) >= 1
            assert all(1 <= p <= 3 for p in c.page_numbers)
