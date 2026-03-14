from datetime import datetime

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    text: str
    doc_name: str
    page_numbers: list[int]
    chunk_index: int
    section_header: str | None = None


class Source(BaseModel):
    document: str
    pages: list[int]
    relevance_score: float


class QueryResult(BaseModel):
    answer: str
    sources: list[Source]
    chunks_used: int


class SearchResult(BaseModel):
    text: str
    document: str
    pages: list[int]
    relevance_score: float
    section_header: str | None = None


class DocumentInfo(BaseModel):
    name: str
    pages: int
    chunks: int
    ingested_at: str


class DocumentListResult(BaseModel):
    documents: list[DocumentInfo]
    total_documents: int
    total_chunks: int


class DocumentSummary(BaseModel):
    document: str
    summary: str
    key_topics: list[str]
    pages: int


class IngestionResult(BaseModel):
    ingested: int
    skipped: int
    failed: int
    errors: list[str] = Field(default_factory=list)
    total_chunks_created: int
