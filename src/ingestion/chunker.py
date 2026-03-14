import re

from src.ingestion.pdf_parser import PageText
from src.models import Chunk


def _find_paragraph_break(text: str, target_pos: int) -> int:
    """Find nearest paragraph break (double newline) near target_pos.

    Searches backward from target_pos, then forward. Falls back to
    sentence boundary, then target_pos itself.
    """
    # Search backward for double newline within 20% of chunk size
    search_range = max(200, int(target_pos * 0.2))
    search_start = max(0, target_pos - search_range)
    segment = text[search_start:target_pos]

    # Prefer paragraph break (double newline)
    last_para = segment.rfind("\n\n")
    if last_para != -1:
        return search_start + last_para + 2

    # Fall back to sentence boundary
    sentence_ends = list(re.finditer(r'[.!?]\s', segment))
    if sentence_ends:
        match = sentence_ends[-1]
        return search_start + match.end()

    # Last resort: single newline
    last_newline = segment.rfind("\n")
    if last_newline != -1:
        return search_start + last_newline + 1

    return target_pos


def _resolve_page_numbers(
    char_offset: int,
    char_end: int,
    page_boundaries: list[tuple[int, int]],  # (char_offset, page_number)
) -> list[int]:
    """Determine which pages a chunk spans based on character offsets."""
    pages: list[int] = []
    for boundary_offset, page_num in page_boundaries:
        # Page starts before chunk ends and page's content could overlap
        if boundary_offset < char_end:
            # Check if this page's content overlaps with chunk
            next_boundary = char_end  # default: page extends to end
            for bo, _ in page_boundaries:
                if bo > boundary_offset:
                    next_boundary = bo
                    break
            if next_boundary > char_offset:
                pages.append(page_num)
    return sorted(set(pages)) if pages else [page_boundaries[0][1]]


def _find_active_header(
    char_offset: int,
    page_boundaries: list[tuple[int, int]],
    page_headers: dict[int, list[str]],
) -> str | None:
    """Find the most recent section header before this chunk's position."""
    current_page = 1
    for boundary_offset, page_num in page_boundaries:
        if boundary_offset <= char_offset:
            current_page = page_num
        else:
            break

    # Walk backward through pages to find the last header
    for page_num in range(current_page, 0, -1):
        headers = page_headers.get(page_num, [])
        if headers:
            return headers[-1]
    return None


def chunk_document(
    doc_name: str,
    pages: list[PageText],
    chunk_size: int = 2000,
) -> list[Chunk]:
    """Split a document's pages into non-overlapping chunks.

    Preserves paragraph boundaries and tracks page numbers per chunk.
    """
    if not pages:
        return []

    # Build full document text with page boundary tracking
    full_text = ""
    page_boundaries: list[tuple[int, int]] = []  # (char_offset, page_number)
    page_headers: dict[int, list[str]] = {}

    for page in pages:
        page_boundaries.append((len(full_text), page.page_number))
        page_headers[page.page_number] = page.section_headers
        full_text += page.text
        if not full_text.endswith("\n"):
            full_text += "\n"

    # Split into chunks
    chunks: list[Chunk] = []
    pos = 0
    chunk_index = 0

    while pos < len(full_text):
        remaining = len(full_text) - pos

        if remaining <= chunk_size:
            # Last chunk — take everything
            chunk_text = full_text[pos:].strip()
            if chunk_text:
                chunks.append(Chunk(
                    text=chunk_text,
                    doc_name=doc_name,
                    page_numbers=_resolve_page_numbers(pos, len(full_text), page_boundaries),
                    chunk_index=chunk_index,
                    section_header=_find_active_header(pos, page_boundaries, page_headers),
                ))
            break

        # Find a good break point near chunk_size
        end_pos = _find_paragraph_break(full_text, pos + chunk_size)

        # Ensure we make progress
        if end_pos <= pos:
            end_pos = pos + chunk_size

        chunk_text = full_text[pos:end_pos].strip()
        if chunk_text:
            chunks.append(Chunk(
                text=chunk_text,
                doc_name=doc_name,
                page_numbers=_resolve_page_numbers(pos, end_pos, page_boundaries),
                chunk_index=chunk_index,
                section_header=_find_active_header(pos, page_boundaries, page_headers),
            ))
            chunk_index += 1

        pos = end_pos

    return chunks
