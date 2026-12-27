"""Tests for the independent SQLite ingestion ledger."""

import sqlite3
from datetime import datetime, timezone

from digest_pipeline.fetcher import Paper
from digest_pipeline.ingestion_ledger import (
    LEGACY_CHUNKER_VERSION,
    IngestionLedger,
    canonicalize_paper_id,
    compute_content_fingerprint,
    is_record_current,
)


def _paper(paper_id="2603.12345", source="arxiv", abstract="Abstract", pdf_path=None):
    return Paper(
        paper_id=paper_id,
        title="Title",
        authors=["Alice"],
        abstract=abstract,
        url=f"https://example.com/{paper_id}",
        published=datetime(2026, 3, 1, tzinfo=timezone.utc),
        source=source,
        pdf_path=pdf_path,
    )


def test_canonicalize_paper_id():
    assert canonicalize_paper_id("2603.12345v2", "arxiv") == "2603.12345"
    assert canonicalize_paper_id("2603.12345", "arxiv") == "2603.12345"
    assert canonicalize_paper_id("hf_2603.12345v1", "huggingface") == "2603.12345"
    assert canonicalize_paper_id("oa_W7237352406", "openalex") == "oa_W7237352406"


def test_compute_content_fingerprint_pdf_vs_abstract(tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 hello")
    fp_pdf = compute_content_fingerprint(_paper(pdf_path=pdf))
    assert fp_pdf.startswith("pdf:")

    pdf.write_bytes(b"%PDF-1.4 changed")
    assert compute_content_fingerprint(_paper(pdf_path=pdf)) != fp_pdf

    fp_abs = compute_content_fingerprint(_paper(pdf_path=None, abstract="abc"))
    assert fp_abs.startswith("abstract:")
    # Missing PDF path falls back cleanly to abstract fingerprint
    fp_missing = compute_content_fingerprint(
        _paper(pdf_path=tmp_path / "missing.pdf", abstract="abc")
    )
    assert fp_missing == fp_abs


def test_ledger_upsert_persists_across_reopen_and_preserves_ingested_at(tmp_path):
    db = tmp_path / "sub" / "ledger.db"
    with IngestionLedger(db) as ledger:
        rec1 = ledger.upsert(
            canonical_paper_id="2603.12345",
            storage_paper_id="2603.12345v1",
            source="arxiv",
            content_fingerprint="pdf:aaa",
            chunker_version="chonkie_minilm_v2:t220:m250",
            embedder_version="onnx_mini_lm_l6_v2:256",
            chunk_count=12,
            status="stored",
        )
        rec2 = ledger.upsert(
            canonical_paper_id="2603.12345",
            storage_paper_id="2603.12345v2",
            source="arxiv",
            content_fingerprint="pdf:bbb",
            chunker_version="chonkie_minilm_v2:t220:m250",
            embedder_version="onnx_mini_lm_l6_v2:256",
            chunk_count=8,
            status="stored",
        )
        assert rec2.ingested_at == rec1.ingested_at

    with IngestionLedger(db) as reopened:
        loaded = reopened.get("2603.12345")
        assert loaded is not None
        assert loaded.storage_paper_id == "2603.12345v2"
        assert loaded.chunk_count == 8
        assert reopened.get_many(["2603.12345", "missing"]) == {"2603.12345": loaded}


def test_is_record_current_rules(tmp_path):
    db = tmp_path / "ledger.db"
    with IngestionLedger(db) as ledger:
        stored = ledger.upsert(
            canonical_paper_id="p1",
            storage_paper_id="p1",
            source="arxiv",
            content_fingerprint="pdf:1",
            chunker_version="v2",
            embedder_version="e1",
            chunk_count=5,
            status="stored",
        )
        legacy = ledger.upsert(
            canonical_paper_id="p2",
            storage_paper_id="p2",
            source="arxiv",
            content_fingerprint="pdf:2",
            chunker_version=LEGACY_CHUNKER_VERSION,
            embedder_version="e1",
            chunk_count=None,
            status="stored",
        )
        unparseable = ledger.upsert(
            canonical_paper_id="p3",
            storage_paper_id="p3",
            source="arxiv",
            content_fingerprint="pdf:3",
            chunker_version="v1",
            embedder_version="e1",
            chunk_count=0,
            status="unparseable",
        )

    assert is_record_current(
        stored, fingerprint="pdf:1", chunker_version="v2", embedder_version="e1"
    )
    assert not is_record_current(
        stored, fingerprint="pdf:changed", chunker_version="v2", embedder_version="e1"
    )
    assert not is_record_current(
        stored, fingerprint="pdf:1", chunker_version="v3", embedder_version="e1"
    )
    assert is_record_current(
        legacy, fingerprint="pdf:2", chunker_version="v2", embedder_version="e1"
    )
    assert not is_record_current(
        legacy, fingerprint="pdf:new", chunker_version="v2", embedder_version="e1"
    )
    assert is_record_current(
        unparseable, fingerprint="pdf:3", chunker_version="v2", embedder_version="e1"
    )
    assert not is_record_current(
        unparseable, fingerprint="pdf:new", chunker_version="v2", embedder_version="e1"
    )


def test_is_record_current_does_not_downgrade_stored_pdf_to_abstract(tmp_path):
    db = tmp_path / "ledger.db"
    with IngestionLedger(db) as ledger:
        stored_pdf = ledger.upsert(
            canonical_paper_id="p_pdf",
            storage_paper_id="p_pdf",
            source="arxiv",
            content_fingerprint="pdf:abc123",
            chunker_version="v2",
            embedder_version="e1",
            chunk_count=20,
            status="stored",
        )
    # Transient PDF download failure yields an abstract fingerprint; must NOT overwrite full PDF
    assert is_record_current(
        stored_pdf, fingerprint="abstract:xyz", chunker_version="v2", embedder_version="e1"
    )


def test_ledger_stores_and_updates_partition(tmp_path):
    db = tmp_path / "ledger.db"
    with IngestionLedger(db) as ledger:
        rec = ledger.upsert(
            canonical_paper_id="2612.00001",
            storage_paper_id="2612.00001",
            source="arxiv",
            content_fingerprint="pdf:1",
            chunker_version="v2",
            embedder_version="e1",
            chunk_count=10,
            status="stored",
            partition="2026-12",
        )
        assert rec.partition == "2026-12"

        updated = ledger.upsert(
            canonical_paper_id="2612.00001",
            storage_paper_id="2612.00001",
            source="arxiv",
            content_fingerprint="pdf:2",
            chunker_version="v2",
            embedder_version="e1",
            chunk_count=8,
            status="stored",
            partition="2027-01",
        )
        assert updated.partition == "2027-01"

    with IngestionLedger(db) as reopened:
        loaded = reopened.get("2612.00001")
        assert loaded is not None
        assert loaded.partition == "2027-01"


def test_ledger_migrates_existing_db_without_partition_column(tmp_path):
    db = tmp_path / "legacy_ledger.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE ingested_papers (
            canonical_paper_id  TEXT PRIMARY KEY,
            storage_paper_id    TEXT NOT NULL,
            source              TEXT NOT NULL,
            content_fingerprint TEXT NOT NULL,
            chunker_version     TEXT NOT NULL,
            embedder_version    TEXT NOT NULL,
            chunk_count         INTEGER,
            status              TEXT NOT NULL,
            ingested_at         TEXT NOT NULL,
            updated_at          TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO ingested_papers VALUES (
            '2612.37828', '2612.37828', 'arxiv', 'pdf:old', 'v2', 'e1', 66,
            'stored', '2026-12-24T12:00:00+00:00', '2026-12-24T12:00:00+00:00'
        )
        """
    )
    conn.commit()
    conn.close()

    with IngestionLedger(db) as ledger:
        existing = ledger.get("2612.37828")
        assert existing is not None
        assert existing.partition == "legacy"
        assert existing.chunk_count == 66

        new_rec = ledger.upsert(
            canonical_paper_id="2612.99999",
            storage_paper_id="2612.99999",
            source="arxiv",
            content_fingerprint="pdf:new",
            chunker_version="v2",
            embedder_version="e1",
            chunk_count=12,
            status="stored",
            partition="2026-12",
        )
        assert new_rec.partition == "2026-12"
