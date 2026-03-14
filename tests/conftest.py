import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.config import Settings
from src.models import Chunk
from src.retrieval.vector_store import VectorStore


FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_PDF = FIXTURES_DIR / "sample_paper.pdf"


@pytest.fixture
def sample_pdf_path() -> Path:
    assert SAMPLE_PDF.exists(), "Run `python tests/create_test_pdf.py` first"
    return SAMPLE_PDF


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        voyage_api_key="test-voyage-key",
        google_api_key="test-google-key",
        docs_dir=FIXTURES_DIR,
        chroma_dir=tmp_path / "chroma",
        chunk_size=2000,
    )


@pytest.fixture
def vector_store(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "chroma")


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            text="First chunk about transformers and attention mechanisms.",
            doc_name="test.pdf",
            page_numbers=[1],
            chunk_index=0,
            section_header="Abstract",
        ),
        Chunk(
            text="Second chunk about experimental methods and data.",
            doc_name="test.pdf",
            page_numbers=[1, 2],
            chunk_index=1,
            section_header="Methods",
        ),
        Chunk(
            text="Third chunk about results and evaluation metrics.",
            doc_name="test.pdf",
            page_numbers=[2, 3],
            chunk_index=2,
            section_header="Results",
        ),
    ]


@pytest.fixture
def sample_embeddings() -> list[list[float]]:
    """3 fake 1024-dim embeddings."""
    return [
        [0.1] * 1024,
        [0.2] * 1024,
        [0.3] * 1024,
    ]


@pytest.fixture
def populated_store(
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
    sample_embeddings: list[list[float]],
) -> VectorStore:
    """A vector store with one document already indexed."""
    vector_store.add_document(
        doc_name="test.pdf",
        chunks=sample_chunks,
        embeddings=sample_embeddings,
        page_count=3,
    )
    return vector_store
