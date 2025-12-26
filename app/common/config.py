"""Configuration management using Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -------------------------------------------------------------------------
    # LLM Configuration
    # -------------------------------------------------------------------------
    llm_provider: Literal["stub", "openai", "gemini", "anthropic"] = Field(
        default="stub",
        description="LLM provider to use",
    )

    # OpenAI
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = Field(default="gpt-4-turbo-preview", description="OpenAI model")

    # Gemini
    google_api_key: str = Field(default="", description="Google API key")
    gemini_model: str = Field(default="gemini-pro", description="Gemini model")

    # Anthropic
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    anthropic_model: str = Field(
        default="claude-3-sonnet-20240229", description="Anthropic model"
    )

    # -------------------------------------------------------------------------
    # Embedding Configuration
    # -------------------------------------------------------------------------
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence-transformers embedding model",
    )

    # -------------------------------------------------------------------------
    # Vector Database Configuration
    # -------------------------------------------------------------------------
    vector_db_type: Literal["faiss", "chroma"] = Field(
        default="faiss",
        description="Vector database type",
    )

    faiss_index_path: str = Field(
        default="./data/faiss_index",
        description="Path to FAISS index directory",
    )

    chroma_persist_directory: str = Field(
        default="./data/chroma_db",
        description="Chroma persistence directory",
    )
    chroma_collection_name: str = Field(
        default="agentic_rag",
        description="Chroma collection name",
    )

    # -------------------------------------------------------------------------
    # Retrieval Configuration
    # -------------------------------------------------------------------------
    retrieval_top_k: int = Field(default=5, description="Number of results to retrieve")
    retrieval_score_threshold: float = Field(
        default=0.8,
        description="Minimum similarity score threshold",
    )
    retrieval_use_mmr: bool = Field(
        default=False,
        description="Use Maximal Marginal Relevance for diversity",
    )
    retrieval_mmr_lambda: float = Field(
        default=0.5,
        description="MMR lambda parameter (0=diversity, 1=relevance)",
    )

    # -------------------------------------------------------------------------
    # Chunking Configuration
    # -------------------------------------------------------------------------
    chunk_size: int = Field(default=1000, description="Chunk size in characters")
    chunk_overlap: int = Field(default=200, description="Chunk overlap in characters")

    # -------------------------------------------------------------------------
    # Agent Configuration
    # -------------------------------------------------------------------------
    agent_max_loops: int = Field(
        default=3,
        description="Maximum number of agent loops",
    )
    agent_timeout: int = Field(
        default=120,
        description="Request timeout in seconds",
    )
    agent_max_input_size: int = Field(
        default=10000,
        description="Maximum input size in characters",
    )

    # -------------------------------------------------------------------------
    # API Configuration
    # -------------------------------------------------------------------------
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_reload: bool = Field(default=True, description="Enable auto-reload")

    # -------------------------------------------------------------------------
    # UI Configuration
    # -------------------------------------------------------------------------
    streamlit_port: int = Field(default=8501, description="Streamlit port")
    api_base_url: str = Field(
        default="http://localhost:8000",
        description="API base URL for UI",
    )

    # -------------------------------------------------------------------------
    # Logging Configuration
    # -------------------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Log level",
    )
    log_format: Literal["json", "console"] = Field(
        default="console",
        description="Log format",
    )

    # -------------------------------------------------------------------------
    # Data Paths
    # -------------------------------------------------------------------------
    docs_path: str = Field(
        default="./data/sample_docs",
        description="Path to documents directory",
    )
    runs_path: str = Field(
        default="./runs",
        description="Path to runs directory",
    )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
