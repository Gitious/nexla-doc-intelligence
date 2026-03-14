from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # API Keys
    voyage_api_key: str
    google_api_key: str

    # Paths
    docs_dir: Path = Path("docs/pdfs")
    chroma_dir: Path = Path(".chroma")

    # Embedding
    embedding_model: str = "voyage-context-3"
    embedding_dimensions: int = 1024
    embedding_batch_max_tokens: int = 80_000  # 120K API limit; conservative for estimation errors
    embedding_doc_max_tokens: int = 10_000  # 32K API limit; very conservative for dense financial docs

    # LLM
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048

    # Chunking
    chunk_size: int = 2000  # chars (~500 tokens)

    # Retrieval
    default_top_k: int = 8


def get_settings() -> Settings:
    return Settings()
