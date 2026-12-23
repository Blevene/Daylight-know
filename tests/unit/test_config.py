"""Tests for the configuration module."""

from pathlib import Path

from digest_pipeline.config import Settings, get_settings


def test_defaults():
    s = Settings(
        _env_file=None,
        llm_api_key="test-key",
        smtp_user="u",
        smtp_password="p",
        email_from="a@b.com",
        email_to="c@d.com",
    )
    assert s.arxiv_topics == ["cs.AI", "cs.LG"]
    assert s.dry_run is True
    assert s.pdf_download_max_retries == 3


def test_ingestion_optimization_defaults():
    s = Settings(
        _env_file=None,
        llm_api_key="test-key",
        smtp_user="u",
        smtp_password="p",
        email_from="a@b.com",
        email_to="c@d.com",
    )
    assert s.pipeline_ingest_subprocess is True
    assert s.pipeline_ingest_queue_size == 0
    assert s.ingestion_ledger_path == Path("./data/ingestion_ledger.db")
    assert s.chunk_target_tokens == 220
    assert s.chunk_max_tokens == 250


def test_get_settings_returns_instance():
    s = get_settings()
    assert isinstance(s, Settings)
