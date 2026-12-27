"""Centralised configuration via environment variables / .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All pipeline-level settings.

    Values are read from environment variables (case-insensitive) and,
    optionally, from a ``.env`` file located in the project root.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── arXiv ───────────────────────────────────────────────────
    arxiv_topics: list[str] = Field(default=["cs.AI", "cs.LG"])
    arxiv_max_results: int = Field(default=50)
    arxiv_fetch_pool: int = Field(default=200)

    # ── LLM (via litellm — supports any provider) ─────────────
    llm_api_key: str = Field(default="")
    llm_model: str = Field(default="openai/gpt-4o-mini")
    llm_max_tokens: int = Field(default=32768)
    llm_api_base: str | None = Field(default=None)

    # ── ChromaDB ────────────────────────────────────────────────
    chroma_persist_dir: Path = Field(default=Path("./data/chromadb"))
    chroma_collection: str = Field(default="research_digest")
    chroma_partitioning_enabled: bool = Field(default=True)
    chroma_partitions_dir: Path | None = Field(default=None)

    @field_validator("chroma_partitions_dir", mode="before")
    @classmethod
    def _empty_chroma_partitions_dir_as_none(cls, v: object) -> object:
        """Treat empty or whitespace-only string overrides as unset (None)."""
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @property
    def resolved_chroma_partitions_dir(self) -> Path:
        """Resolve monthly ChromaDB partitions directory, following any symlink on ``chroma_persist_dir``."""
        if self.chroma_partitions_dir is not None:
            return self.chroma_partitions_dir
        return self.chroma_persist_dir.resolve().parent / "chromadb_partitions"

    # ── Email / SMTP ────────────────────────────────────────────
    smtp_host: str = Field(default="smtp.gmail.com")
    smtp_port: int = Field(default=587)
    smtp_user: str = Field(default="")
    smtp_password: str = Field(default="")
    email_from: str = Field(default="")
    email_to: str = Field(default="")

    # ── Pipeline mode ───────────────────────────────────────────
    dry_run: bool = Field(default=True)

    # ── HuggingFace (optional) ──────────────────────────────────
    huggingface_enabled: bool = Field(default=False)
    huggingface_token: str = Field(default="")
    huggingface_max_results: int = Field(default=20)

    # ── OpenAlex (optional) ────────────────────────────────────────
    openalex_enabled: bool = Field(default=False)
    openalex_api_key: str = Field(default="")
    openalex_email: str = Field(default="")
    openalex_max_results: int = Field(default=20)
    openalex_query: str = Field(default="machine learning")
    openalex_fields: list[str] = Field(default_factory=list)
    openalex_interest_profile: str = Field(default="")
    openalex_interest_keywords: list[str] = Field(default_factory=list)
    openalex_fetch_pool: int = Field(default=100)

    # ── Post-processing (optional) ──────────────────────────────
    postprocessing_implications: bool = Field(default=True)
    postprocessing_critiques: bool = Field(default=True)
    postprocessing_eli5: bool = Field(default=True)

    # ── Pipeline performance ─────────────────────────────────
    pipeline_ingest_workers: int = Field(default=4)
    pipeline_ingest_subprocess: bool = Field(default=True)
    pipeline_ingest_queue_size: int = Field(default=0, ge=0)
    pipeline_postprocess_parallel: bool = Field(default=True)

    # ── Ingestion ledger & chunking ──────────────────────────
    ingestion_ledger_path: Path = Field(default=Path("./data/ingestion_ledger.db"))
    chunk_target_tokens: int = Field(default=220, ge=1, le=254)
    chunk_max_tokens: int = Field(default=250, ge=1, le=254)

    @model_validator(mode="after")
    def _validate_chunk_token_bounds(self) -> Settings:
        if self.chunk_target_tokens > self.chunk_max_tokens:
            raise ValueError(
                f"chunk_target_tokens ({self.chunk_target_tokens}) must be <= "
                f"chunk_max_tokens ({self.chunk_max_tokens})"
            )
        return self

    # ── Interest-based ranking (pipeline-wide) ───────────────
    interest_profile: str = Field(default="")
    interest_keywords: list[str] = Field(default_factory=list)

    # ── Cross-day deduplication ────────────────────────────────
    dedup_history_days: int = Field(default=30)

    @property
    def resolved_interest_profile(self) -> str:
        """Return the best available interest profile, checking pipeline-wide then OpenAlex."""
        return self.interest_profile or self.openalex_interest_profile

    # ── PDF download ────────────────────────────────────────────
    pdf_download_max_retries: int = Field(default=3)
    pdf_download_workers: int = Field(default=8)

    # ── PDF archive (optional) ───────────────────────────────
    pdf_archive_dir: str = Field(default="")

    @property
    def pdf_archive_db(self) -> Path | None:
        """Path to the DuckDB archive index, or None if archiving is disabled."""
        if not self.pdf_archive_dir:
            return None
        return Path(self.pdf_archive_dir) / "archive.duckdb"


def get_settings() -> Settings:
    """Return a fresh ``Settings`` instance from environment / ``.env``."""
    return Settings()
