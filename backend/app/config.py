from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration, overridable via environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # API
    api_title: str = "Academic Paper Q&A API"
    api_version: str = "2.1.0"
    cors_origins: list[str] = ["*"]

    # Storage
    chroma_persist_dir: str = "./chroma_db"
    collection_name: str = "academic_papers"

    # Embeddings
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # Chunking
    chunk_size_words: int = 512
    chunk_overlap_sentences: int = 2

    # LLM provider
    llm_provider: Literal["ollama", "openai", "anthropic"] = "ollama"
    llm_temperature: float = 0.3
    llm_num_predict: int = 1024

    # Ollama
    ollama_host: str = "http://localhost:11434"
    ollama_default_model: str | None = None
    ollama_timeout_seconds: int = 10

    # OpenAI
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    # Anthropic
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-3-5-haiku-20241022"

    # Re-ranking
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidate_multiplier: int = 4
    rerank_max_candidates: int = 50

    # Uploads
    max_upload_size_mb: int = 25

    # Security
    api_key: str | None = None
    rate_limit_enabled: bool = True
    rate_limit_query: str = "20/minute"
    rate_limit_upload: str = "10/minute"


@lru_cache
def get_settings() -> Settings:
    return Settings()
