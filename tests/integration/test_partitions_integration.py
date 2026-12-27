"""Isolated integration tests for monthly ChromaDB partitioning and federated search.

All tests operate exclusively in ``tmp_path`` with generated PDFs, temporary
ChromaDB directories, and a temporary SQLite ingestion ledger.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import chromadb
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from digest_pipeline import ingest as ingest_mod
from digest_pipeline.fetcher import Paper
from digest_pipeline.ingest import ingest_papers_in_process
from digest_pipeline.ingestion_ledger import IngestionLedger
from digest_pipeline.partitions import (
    LEGACY_PARTITION,
    list_partitions,
    partition_path,
    search_partitions,
)


def _make_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Create a multi-page PDF at *path* from a list of per-page line lists."""
    c = canvas.Canvas(str(path), pagesize=letter)
    for page_lines in pages:
        y = 750
        for line in page_lines:
            c.drawString(50, y, line)
            y -= 16
            if y < 60:
                c.showPage()
                y = 750
        c.showPage()
    c.save()
    return path


def _paper(paper_id: str, pdf_path: Path) -> Paper:
    return Paper(
        paper_id=paper_id,
        title=f"Partition Integration Paper {paper_id}",
        authors=["Alice Researcher", "Bob Engineer"],
        abstract="Abstract for partition integration testing.",
        url=f"https://arxiv.org/abs/{paper_id}",
        published=datetime(2026, 12, 1, tzinfo=timezone.utc),
        source="arxiv",
        pdf_path=pdf_path,
        categories=["cs.AI"],
    )


@pytest.mark.integration
@pytest.mark.timeout(120)
def test_multi_month_ingestion_and_federated_search(make_settings, tmp_path, monkeypatch):
    """Ingesting across two months creates separate partitions and federated search merges hits."""
    pdf_nov = _make_pdf(
        tmp_path / "paper_nov.pdf",
        [
            [
                f"Paragraph {i}: transformer attention scaling laws for neural language modeling."
                for i in range(12)
            ]
        ],
    )
    pdf_dec = _make_pdf(
        tmp_path / "paper_dec.pdf",
        [
            [
                f"Paragraph {i}: diffusion models for scientific protein structure prediction."
                for i in range(12)
            ]
        ],
    )
    paper_nov = _paper("2611.00001", pdf_nov)
    paper_dec = _paper("2612.00002", pdf_dec)

    settings = make_settings(
        chroma_persist_dir=tmp_path / "chromadb",
        chroma_collection="int_partitions_multi",
        chroma_partitioning_enabled=True,
        ingestion_ledger_path=tmp_path / "ledger.db",
        pipeline_ingest_subprocess=False,
        pipeline_ingest_workers=1,
    )

    monkeypatch.setattr(ingest_mod, "active_partition_name", lambda now=None: "2026-11")
    run_nov = ingest_papers_in_process([paper_nov], settings)
    assert run_nov.stats.newly_ingested == 1

    monkeypatch.setattr(ingest_mod, "active_partition_name", lambda now=None: "2026-12")
    run_dec = ingest_papers_in_process([paper_dec], settings)
    assert run_dec.stats.newly_ingested == 1

    assert list_partitions(settings) == ["2026-12", "2026-11"]

    nov_dir = partition_path("2026-11", settings)
    dec_dir = partition_path("2026-12", settings)
    assert nov_dir.is_dir()
    assert dec_dir.is_dir()
    assert nov_dir != dec_dir
    assert not settings.chroma_persist_dir.exists()

    hits = search_partitions(
        "transformer attention neural language modeling and protein structure diffusion",
        settings,
        n_results=10,
    )
    assert {h.partition for h in hits} == {"2026-11", "2026-12"}
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)

    nov_hits = [h for h in hits if h.partition == "2026-11"]
    dec_hits = [h for h in hits if h.partition == "2026-12"]
    assert all(h.doc_id.startswith("2611.00001_chunk_") for h in nov_hits)
    assert any("language modeling" in h.document.lower() for h in nov_hits)
    assert all(h.doc_id.startswith("2612.00002_chunk_") for h in dec_hits)
    assert any("protein structure" in h.document.lower() for h in dec_hits)


@pytest.mark.integration
@pytest.mark.timeout(120)
def test_cross_month_revision_moves_paper_and_cleans_prior_partition(
    make_settings, tmp_path, monkeypatch
):
    """Revising a paper in a new month deletes old-partition chunks and updates the ledger."""
    pdf_path = tmp_path / "revised_cross_month.pdf"
    _make_pdf(
        pdf_path,
        [
            [
                f"November draft {i}: coral reef bleaching surveys and ocean temperature anomalies."
                for i in range(12)
            ]
        ],
    )
    paper = _paper("2611.10001", pdf_path)

    settings = make_settings(
        chroma_persist_dir=tmp_path / "chromadb",
        chroma_collection="int_partitions_revision",
        chroma_partitioning_enabled=True,
        ingestion_ledger_path=tmp_path / "ledger.db",
        pipeline_ingest_subprocess=False,
        pipeline_ingest_workers=1,
    )

    monkeypatch.setattr(ingest_mod, "active_partition_name", lambda now=None: "2026-11")
    run1 = ingest_papers_in_process([paper], settings)
    assert run1.stats.newly_ingested == 1
    assert run1.stats.total_chunks >= 1

    nov_client = chromadb.PersistentClient(path=str(partition_path("2026-11", settings)))
    nov_coll = nov_client.get_collection(settings.chroma_collection)
    assert any(doc_id.startswith("2611.10001_chunk_") for doc_id in nov_coll.get(include=[])["ids"])

    _make_pdf(
        pdf_path,
        [
            [
                f"December revision {i}: sparse mixture-of-experts routing for low-latency inference."
                for i in range(12)
            ]
        ],
    )
    monkeypatch.setattr(ingest_mod, "active_partition_name", lambda now=None: "2026-12")
    run2 = ingest_papers_in_process([paper], settings)
    assert run2.stats.newly_ingested == 1
    assert run2.stats.revisions == 1
    revised_chunks = run2.stats.total_chunks
    assert revised_chunks >= 1

    nov_ids_after = set(nov_coll.get(include=[])["ids"])
    assert not any(doc_id.startswith("2611.10001_chunk_") for doc_id in nov_ids_after)

    dec_client = chromadb.PersistentClient(path=str(partition_path("2026-12", settings)))
    dec_coll = dec_client.get_collection(settings.chroma_collection)
    dec_ids = set(dec_coll.get(include=[])["ids"])
    expected_ids = {f"2611.10001_chunk_{i}" for i in range(revised_chunks)}
    assert expected_ids.issubset(dec_ids)

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        rec = ledger.get("2611.10001")
        assert rec is not None
        assert rec.partition == "2026-12"
        assert rec.status == "stored"
        assert rec.chunk_count == revised_chunks

    hits = search_partitions(
        "coral reef bleaching and mixture-of-experts routing inference",
        settings,
        n_results=10,
    )
    assert hits
    assert all(h.partition == "2026-12" for h in hits)
    assert all("coral reef" not in h.document.lower() for h in hits)
    assert any("mixture-of-experts" in h.document.lower() for h in hits)


@pytest.mark.integration
@pytest.mark.timeout(120)
def test_legacy_revision_leaves_legacy_untouched_and_filters_stale_hits(
    make_settings, tmp_path, monkeypatch
):
    """Revising a legacy paper writes to the active partition and filters stale legacy hits."""
    pdf_path = tmp_path / "legacy_paper.pdf"
    _make_pdf(
        pdf_path,
        [
            [
                f"Legacy text {i}: geothermal drilling simulations in volcanic basalt formations."
                for i in range(12)
            ]
        ],
    )
    paper = _paper("2610.20001", pdf_path)

    legacy_settings = make_settings(
        chroma_persist_dir=tmp_path / "chromadb",
        chroma_collection="int_partitions_legacy",
        chroma_partitioning_enabled=False,
        ingestion_ledger_path=tmp_path / "ledger.db",
        pipeline_ingest_subprocess=False,
        pipeline_ingest_workers=1,
    )

    run1 = ingest_papers_in_process([paper], legacy_settings)
    assert run1.stats.newly_ingested == 1
    assert run1.stats.total_chunks >= 1

    legacy_client = chromadb.PersistentClient(path=str(legacy_settings.chroma_persist_dir))
    legacy_coll = legacy_client.get_collection(legacy_settings.chroma_collection)
    legacy_snapshot_before = legacy_coll.get(include=["documents"])
    legacy_ids_before = set(legacy_snapshot_before["ids"])
    legacy_docs_before = dict(
        zip(legacy_snapshot_before["ids"], legacy_snapshot_before["documents"], strict=True)
    )
    assert any(doc_id.startswith("2610.20001_chunk_") for doc_id in legacy_ids_before)

    legacy_sqlite = legacy_settings.chroma_persist_dir / "chroma.sqlite3"
    legacy_mtime_before = legacy_sqlite.stat().st_mtime_ns

    _make_pdf(
        pdf_path,
        [
            [
                f"Revised text {i}: cryptographic lattice signatures for post-quantum authentication."
                for i in range(12)
            ]
        ],
    )
    partitioned_settings = make_settings(
        chroma_persist_dir=tmp_path / "chromadb",
        chroma_collection="int_partitions_legacy",
        chroma_partitioning_enabled=True,
        ingestion_ledger_path=tmp_path / "ledger.db",
        pipeline_ingest_subprocess=False,
        pipeline_ingest_workers=1,
    )

    monkeypatch.setattr(ingest_mod, "active_partition_name", lambda now=None: "2026-12")
    run2 = ingest_papers_in_process([paper], partitioned_settings)
    assert run2.stats.newly_ingested == 1
    assert run2.stats.revisions == 1
    revised_chunks = run2.stats.total_chunks
    assert revised_chunks >= 1

    assert legacy_sqlite.stat().st_mtime_ns == legacy_mtime_before

    legacy_snapshot_after = legacy_coll.get(include=["documents"])
    legacy_ids_after = set(legacy_snapshot_after["ids"])
    legacy_docs_after = dict(
        zip(legacy_snapshot_after["ids"], legacy_snapshot_after["documents"], strict=True)
    )
    assert legacy_ids_after == legacy_ids_before
    assert legacy_docs_after == legacy_docs_before

    dec_client = chromadb.PersistentClient(
        path=str(partition_path("2026-12", partitioned_settings))
    )
    dec_coll = dec_client.get_collection(partitioned_settings.chroma_collection)
    dec_ids = set(dec_coll.get(include=[])["ids"])
    expected_ids = {f"2610.20001_chunk_{i}" for i in range(revised_chunks)}
    assert expected_ids.issubset(dec_ids)

    with IngestionLedger(partitioned_settings.ingestion_ledger_path) as ledger:
        rec = ledger.get("2610.20001")
        assert rec is not None
        assert rec.partition == "2026-12"
        assert rec.status == "stored"
        assert rec.chunk_count == revised_chunks

    hits = search_partitions(
        "geothermal drilling and cryptographic lattice post-quantum authentication",
        partitioned_settings,
        n_results=10,
        include_legacy=True,
    )
    assert hits
    assert all(h.partition == "2026-12" for h in hits)
    assert all(h.partition != LEGACY_PARTITION for h in hits)
    assert all("geothermal drilling" not in h.document.lower() for h in hits)
    assert any("cryptographic lattice" in h.document.lower() for h in hits)
