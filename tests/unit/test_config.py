"""Tests for the configuration module."""

from pathlib import Path

import pytest
from pydantic import ValidationError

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


def test_ingestion_settings_validation_rejects_invalid_bounds():
    base = {
        "_env_file": None,
        "llm_api_key": "test-key",
        "smtp_user": "u",
        "smtp_password": "p",
        "email_from": "a@b.com",
        "email_to": "c@d.com",
    }
    with pytest.raises(ValidationError):
        Settings(**base, chunk_target_tokens=260, chunk_max_tokens=250)
    with pytest.raises(ValidationError):
        Settings(**base, chunk_max_tokens=255)
    with pytest.raises(ValidationError):
        Settings(**base, chunk_max_tokens=0)
    with pytest.raises(ValidationError):
        Settings(**base, pipeline_ingest_queue_size=-1)


def test_chroma_partitioning_defaults_and_override(tmp_path):
    s = Settings(
        _env_file=None,
        llm_api_key="test-key",
        chroma_persist_dir=tmp_path / "chromadb",
    )
    assert s.chroma_partitioning_enabled is True
    assert s.chroma_partitions_dir is None
    assert s.resolved_chroma_partitions_dir == (tmp_path / "chromadb_partitions").resolve()

    explicit = tmp_path / "custom_parts"
    s2 = Settings(
        _env_file=None,
        llm_api_key="test-key",
        chroma_persist_dir=tmp_path / "chromadb",
        chroma_partitions_dir=explicit,
    )
    assert s2.resolved_chroma_partitions_dir == explicit


def test_resolved_chroma_partitions_dir_follows_symlink(tmp_path):
    tank_dir = tmp_path / "tank" / "Daylight-know-data"
    target = tank_dir / "chromadb"
    target.mkdir(parents=True)
    local_data = tmp_path / "repo" / "data"
    local_data.mkdir(parents=True)
    link = local_data / "chromadb"
    link.symlink_to(target)

    s = Settings(_env_file=None, llm_api_key="test-key", chroma_persist_dir=link)
    assert s.resolved_chroma_partitions_dir == tank_dir.resolve() / "chromadb_partitions"


def test_empty_chroma_partitions_dir_treated_as_none(tmp_path):
    for raw in ("", "   "):
        s = Settings(
            _env_file=None,
            llm_api_key="test-key",
            chroma_persist_dir=tmp_path / "chromadb",
            chroma_partitions_dir=raw,
        )
        assert s.chroma_partitions_dir is None
        assert s.resolved_chroma_partitions_dir == (tmp_path / "chromadb_partitions").resolve()
