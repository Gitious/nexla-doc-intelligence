from dataclasses import dataclass
from pathlib import Path

import fitz


@dataclass
class PageText:
    page_number: int  # 1-indexed
    text: str
    section_headers: list[str]


def extract_section_headers(page: fitz.Page) -> list[str]:
    """Detect section headers by font size — lines significantly larger than body text."""
    headers: list[str] = []
    blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]

    for block in blocks:
        if block.get("type") != 0:  # text blocks only
            continue
        for line in block.get("lines", []):
            line_text = ""
            max_font_size = 0.0
            for span in line.get("spans", []):
                line_text += span.get("text", "")
                max_font_size = max(max_font_size, span.get("size", 0.0))

            line_text = line_text.strip()
            if not line_text or len(line_text) > 200:
                continue

            # Headers are typically >= 13pt or bold with >= 11pt
            is_large = max_font_size >= 13.0
            is_bold = any(
                "bold" in span.get("font", "").lower()
                for span in line.get("spans", [])
            )
            is_medium_bold = is_bold and max_font_size >= 11.0

            if is_large or is_medium_bold:
                headers.append(line_text)

    return headers


def parse_pdf(pdf_path: Path) -> list[PageText]:
    """Extract text and section headers from each page of a PDF."""
    pages: list[PageText] = []
    doc = fitz.open(pdf_path)

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if not text or not text.strip():
                continue

            headers = extract_section_headers(page)
            pages.append(PageText(
                page_number=page_num + 1,
                text=text,
                section_headers=headers,
            ))
    finally:
        doc.close()

    return pages


def parse_pdf_directory(directory: Path) -> dict[str, list[PageText]]:
    """Parse all PDFs in a directory. Returns {filename: [PageText, ...]}."""
    results: dict[str, list[PageText]] = {}

    if not directory.exists():
        raise FileNotFoundError(f"PDF directory not found: {directory}")

    for pdf_path in sorted(directory.rglob("*.pdf")):
        try:
            pages = parse_pdf(pdf_path)
            if pages:
                results[pdf_path.name] = pages
        except fitz.FileDataError:
            # Corrupted PDF — skip it, caller handles reporting
            continue

    return results
