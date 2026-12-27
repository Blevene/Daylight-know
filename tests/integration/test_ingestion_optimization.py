"""Isolated integration tests for the ingestion optimizations.

All tests operate exclusively in ``tmp_path`` with generated PDFs, a temporary
ChromaDB persistent directory, and a temporary SQLite ingestion ledger.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import chromadb
import numpy as np
import pytest
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from digest_pipeline.embedder import PersistentMiniLMEmbedder
from digest_pipeline.fetcher import Paper
from digest_pipeline.ingest import ingest_papers_in_process
from digest_pipeline.ingest_worker import ingest_papers
from digest_pipeline.ingestion_ledger import IngestionLedger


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
        title=f"Integration Paper {paper_id}",
        authors=["Alice Researcher", "Bob Engineer"],
        abstract="Abstract for integration testing.",
        url=f"https://arxiv.org/abs/{paper_id}",
        published=datetime(2026, 3, 15, tzinfo=timezone.utc),
        source="arxiv",
        pdf_path=pdf_path,
        categories=["cs.AI"],
    )


@pytest.mark.integration
@pytest.mark.timeout(120)
def test_persistent_embedder_matches_chroma_default_vectors():
    """PersistentMiniLMEmbedder must agree bit-for-bit with Chroma's default embedder."""
    docs = [
        "Transformers rely on self-attention mechanisms across token sequences.",
        "HNSW graphs trade resident memory for sub-linear nearest-neighbor search.",
        "SQLite WAL mode supports atomic per-paper checkpointing during ingestion.",
    ]
    embedder = PersistentMiniLMEmbedder()
    embedder.warmup()
    persistent_vecs = embedder.embed(docs)
    default_vecs = DefaultEmbeddingFunction()(docs)

    assert len(persistent_vecs) == len(default_vecs) == 3
    for pv, dv in zip(persistent_vecs, default_vecs):
        assert pv.shape == (384,)
        assert np.allclose(pv, dv, atol=1e-6)


@pytest.mark.integration
@pytest.mark.timeout(120)
def test_overlapping_runs_skip_reembedding_while_preserving_digest_eligibility(
    make_settings, tmp_path
):
    """Run 2 skips already-ingested papers while returning them for digest selection."""
    pdf1 = _make_pdf(
        tmp_path / "p1.pdf",
        [
            [
                f"Paragraph {i}: attention scaling laws and neural language modeling."
                for i in range(15)
            ]
        ],
    )
    pdf2 = _make_pdf(
        tmp_path / "p2.pdf",
        [
            [
                f"Paragraph {i}: diffusion models for scientific protein structure prediction."
                for i in range(15)
            ]
        ],
    )
    papers = [_paper("2603.90001", pdf1), _paper("2603.90002", pdf2)]

    settings = make_settings(
        chroma_persist_dir=tmp_path / "chromadb",
        chroma_collection="int_overlap",
        ingestion_ledger_path=tmp_path / "ledger.db",
        pipeline_ingest_subprocess=False,
        pipeline_ingest_workers=2,
    )

    run1 = ingest_papers_in_process(papers, settings)
    assert len(run1.processed_papers) == 2
    assert run1.stats.newly_ingested == 2
    assert run1.stats.skipped_ledger == 0
    assert run1.stats.total_chunks >= 2

    run2 = ingest_papers_in_process(papers, settings)
    assert len(run2.processed_papers) == 2
    assert run2.stats.newly_ingested == 0
    assert run2.stats.skipped_ledger == 2


@pytest.mark.integration
@pytest.mark.timeout(120)
def test_revised_shorter_pdf_removes_obsolete_chroma_chunks(make_settings, tmp_path):
    """Revising a paper to a shorter PDF upserts new chunks and removes trailing IDs."""
    pdf_path = tmp_path / "revised.pdf"
    long_pages = [
        [
            f"Section {page_idx + 1}. Methods and experimental analysis for system variant {page_idx}."
        ]
        + [
            f"Line {line_idx}: detailed benchmark measurements of latency, throughput, and memory "
            f"across diverse distributed hardware accelerators and quantization regimes."
            for line_idx in range(30)
        ]
        for page_idx in range(3)
    ]
    _make_pdf(pdf_path, long_pages)

    settings = make_settings(
        chroma_persist_dir=tmp_path / "chromadb",
        chroma_collection="int_revision",
        chroma_partitioning_enabled=False,
        ingestion_ledger_path=tmp_path / "ledger.db",
        pipeline_ingest_subprocess=False,
        pipeline_ingest_workers=1,
    )

    p = _paper("2603.90010", pdf_path)
    run1 = ingest_papers_in_process([p], settings)
    assert run1.stats.newly_ingested == 1
    initial_chunks = run1.stats.total_chunks
    assert initial_chunks >= 3

    # Overwrite with a much shorter revised PDF
    _make_pdf(pdf_path, [["Revised concise note: single short paragraph summary of findings."]])
    run2 = ingest_papers_in_process([p], settings)
    assert run2.stats.newly_ingested == 1
    assert run2.stats.revisions == 1
    revised_chunks = run2.stats.total_chunks
    assert revised_chunks < initial_chunks

    client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
    coll = client.get_collection(settings.chroma_collection)
    all_ids = set(coll.get(include=[])["ids"])
    expected_ids = {f"2603.90010_chunk_{i}" for i in range(revised_chunks)}
    obsolete_ids = {f"2603.90010_chunk_{i}" for i in range(revised_chunks, initial_chunks)}

    assert expected_ids.issubset(all_ids)
    assert all_ids.isdisjoint(obsolete_ids)

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        rec = ledger.get("2603.90010")
        assert rec is not None
        assert rec.chunk_count == revised_chunks


@pytest.mark.integration
@pytest.mark.timeout(120)
def test_subprocess_isolation_persists_chroma_and_ledger_durably(make_settings, tmp_path):
    """Subprocess ingestion returns original Paper objects and commits Chroma + ledger durably."""
    pdf_path = _make_pdf(
        tmp_path / "subproc.pdf",
        [
            [
                f"Subprocess line {i}: verifying isolated child process writes durably."
                for i in range(12)
            ]
        ],
    )
    paper = _paper("2603.90020", pdf_path)
    settings = make_settings(
        chroma_persist_dir=tmp_path / "chromadb",
        chroma_collection="int_subprocess",
        chroma_partitioning_enabled=False,
        ingestion_ledger_path=tmp_path / "ledger.db",
        pipeline_ingest_subprocess=True,
        pipeline_ingest_workers=2,
    )

    processed = ingest_papers([paper], settings)
    assert processed == [paper]
    assert processed[0] is paper

    client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
    coll = client.get_collection(settings.chroma_collection)
    ids = coll.get(include=[])["ids"]
    assert "2603.90020_chunk_0" in ids

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        rec = ledger.get("2603.90020")
        assert rec is not None
        assert rec.status == "stored"
        assert rec.chunk_count == len(ids)
