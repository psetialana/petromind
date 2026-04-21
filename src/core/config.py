"""
src/core/config.py – Centralised application configuration.

All settings are read from environment variables (via pydantic-settings) so
that no secrets are hard-coded and the system is fully configurable at
deployment time (Docker, .env file, CI/CD secrets, etc.).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application-wide configuration loaded from environment variables.

    Priority order (highest → lowest):
    1. OS environment variables
    2. .env file in the working directory
    3. Default values declared below
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── vLLM / OpenAI-compatible API ─────────────────────────────────────
    vllm_base_url: str = Field(
        default="http://localhost:7009/v1",
        alias="VLLM_BASE_URL",
        description="Base URL of the OpenAI-compatible vLLM endpoint.",
    )
    vllm_api_key: str = Field(
        default="not-needed",
        alias="VLLM_API_KEY",
        description="API key for the vLLM endpoint.",
    )
    vllm_model_name: str = Field(
        default="default-model",
        alias="VLLM_MODEL_NAME",
        description="Model name served by vLLM.",
    )

    # ── LLM generation parameters ────────────────────────────────────────
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=2048, ge=64)
    llm_timeout: int = Field(default=120, ge=10)

    # ── Embedding model ───────────────────────────────────────────────────
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )

    # ── File system paths ─────────────────────────────────────────────────
    data_dir: str = Field(default="./data", alias="DATA_DIR")
    vector_store_path: str = Field(
        default="./data/vector_store.json", alias="VECTOR_STORE_PATH"
    )
    upload_dir: str = Field(default="./data/uploads", alias="UPLOAD_DIR")

    # ── RAG hyper-parameters ──────────────────────────────────────────────
    chunk_size: int = Field(default=512, alias="CHUNK_SIZE", ge=64)
    chunk_overlap: int = Field(default=64, alias="CHUNK_OVERLAP", ge=0)
    top_k_results: int = Field(default=5, alias="TOP_K_RESULTS", ge=1)

    # ── Search tool ───────────────────────────────────────────────────────
    tavily_api_key: Optional[str] = Field(default=None, alias="TAVILY_API_KEY")

    # ── Currency API ──────────────────────────────────────────────────────
    currency_api_url: str = Field(
        default="https://api.exchangerate-api.com/v4/latest",
        alias="CURRENCY_API_URL",
        description="Base URL for the currency exchange rate API.",
    )

    # ── Logging ───────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # ── Derived properties ────────────────────────────────────────────────
    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper

    @property
    def data_path(self) -> Path:
        """Resolved Path object for the data directory."""
        p = Path(self.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def vector_store_path_obj(self) -> Path:
        """Resolved Path object for the vector store JSON file."""
        return Path(self.vector_store_path)

    @property
    def upload_path(self) -> Path:
        """Resolved Path object for the uploads directory."""
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


# ---------------------------------------------------------------------------
# Singleton instance — import this everywhere instead of re-instantiating
# ---------------------------------------------------------------------------
settings = Settings()
