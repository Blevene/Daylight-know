"""Tests for the decoupled producer/consumer ingestion engine."""

import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from digest_pipeline.chunker import TextChunk, chunker_version
from digest_pipeline.embedder import EMBEDDER_VERSION
from digest_pipeline.extractor import ExtractionResult
from digest_pipeline.fetcher import Paper
from digest_pipeline.ingest import ingest_papers_in_process
from digest_pipeline.ingest_worker import (
    EXIT_CHROMA_ERROR,
    _deserialize_paper,
    _serialize_paper,
    ingest_papers,
    ingest_papers_subprocess,
)
from digest_pipeline.ingestion_ledger import (
    LEGACY_CHUNKER_VERSION,
    IngestionLedger,
    compute_content_fingerprint,
)
from digest_pipeline.vectorstore import VectorStoreError


def _make_paper(paper_id="2603.00001", abstract="Some abstract.", pdf_path=None, source="arxiv"):
    return Paper(
        paper_id=paper_id,
        title=f"Title {paper_id}",
        authors=["Alice"],
        abstract=abstract,
        url=f"https://arxiv.org/abs/{paper_id}",
        published=datetime(2026, 3, 1, tzinfo=timezone.utc),
        source=source,
        pdf_path=pdf_path,
    )


def _settings(make_settings, tmp_path, **overrides):
    defaults = {
        "ingestion_ledger_path": tmp_path / "ledger.db",
        "chroma_persist_dir": tmp_path / "chroma",
        "chroma_partitioning_enabled": False,
        "pipeline_ingest_subprocess": False,
        "pipeline_ingest_workers": 2,
    }
    defaults.update(overrides)
    return make_settings(**defaults)


@patch("digest_pipeline.ingest._get_collection")
def test_all_ledger_hits_never_open_chroma_and_keep_digest_eligibility(
    mock_get_coll, make_settings, tmp_path
):
    settings = _settings(make_settings, tmp_path)
    p1 = _make_paper("2603.00001", abstract="A")
    p2 = _make_paper("2603.00002", abstract="B")

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        ledger.upsert(
            canonical_paper_id="2603.00001",
            storage_paper_id="2603.00001",
            source="arxiv",
            content_fingerprint=compute_content_fingerprint(p1),
            chunker_version=chunker_version(
                settings.chunk_target_tokens, settings.chunk_max_tokens
            ),
            embedder_version=EMBEDDER_VERSION,
            chunk_count=3,
            status="stored",
        )
        ledger.upsert(
            canonical_paper_id="2603.00002",
            storage_paper_id="2603.00002",
            source="arxiv",
            content_fingerprint=compute_content_fingerprint(p2),
            chunker_version=chunker_version(
                settings.chunk_target_tokens, settings.chunk_max_tokens
            ),
            embedder_version=EMBEDDER_VERSION,
            chunk_count=0,
            status="unparseable",
        )

    result = ingest_papers_in_process([p1, p2], settings)

    mock_get_coll.assert_not_called()
    assert result.processed_papers == [p1]
    assert result.stats.skipped_ledger == 2


@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest.check_existing_papers", return_value={"2603.00010": "stored"})
@patch("digest_pipeline.ingest._get_collection")
def test_chroma_backfill_on_ledger_miss_skips_embedding(
    mock_get_coll, mock_check, mock_emb_cls, make_settings, tmp_path
):
    settings = _settings(make_settings, tmp_path)
    p = _make_paper("2603.00010", abstract="Legacy paper")

    result = ingest_papers_in_process([p], settings)

    assert result.processed_papers == [p]
    assert result.stats.skipped_chroma == 1
    mock_emb_cls.assert_not_called()
    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        rec = ledger.get("2603.00010")
        assert rec is not None
        assert rec.chunker_version == LEGACY_CHUNKER_VERSION
        assert rec.chunk_count is None


@patch("digest_pipeline.ingest.delete_ids")
@patch("digest_pipeline.ingest.store_chunks")
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest._get_collection")
def test_revision_deletes_obsolete_trailing_chunks_after_upsert(
    mock_get_coll,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_chunk_stats,
    mock_store,
    mock_del,
    make_settings,
    tmp_path,
):
    settings = _settings(make_settings, tmp_path)
    p = _make_paper("2603.00020", abstract="Revised shorter text")
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384, [0.2] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_chunk_stats.return_value = ([TextChunk("c0", 0), TextChunk("c1", 1)], 4)

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        ledger.upsert(
            canonical_paper_id="2603.00020",
            storage_paper_id="2603.00020",
            source="arxiv",
            content_fingerprint="abstract:old",
            chunker_version="chonkie_minilm_v2:t220:m250",
            embedder_version="onnx_mini_lm_l6_v2:256",
            chunk_count=5,
            status="stored",
        )

    result = ingest_papers_in_process([p], settings)

    assert result.processed_papers == [p]
    mock_store.assert_called_once()
    mock_del.assert_called_once_with(
        ["2603.00020_chunk_2", "2603.00020_chunk_3", "2603.00020_chunk_4"],
        mock_get_coll.return_value,
    )
    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        assert ledger.get("2603.00020").chunk_count == 2


@patch("digest_pipeline.ingest.delete_ids")
@patch("digest_pipeline.ingest.store_chunks")
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest._get_collection")
def test_legacy_revision_probes_and_deletes_trailing_chunks(
    mock_get_coll,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_chunk_stats,
    mock_store,
    mock_del,
    make_settings,
    tmp_path,
):
    settings = _settings(make_settings, tmp_path)
    p = _make_paper("2603.00022", abstract="Updated legacy paper")
    mock_coll = MagicMock()
    mock_coll.get.side_effect = [{"ids": ["2603.00022_chunk_1", "2603.00022_chunk_2"]}, {"ids": []}]
    mock_get_coll.return_value = mock_coll
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_chunk_stats.return_value = ([TextChunk("c0", 0)], 1)

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        ledger.upsert(
            canonical_paper_id="2603.00022",
            storage_paper_id="2603.00022",
            source="arxiv",
            content_fingerprint="abstract:old-legacy",
            chunker_version=LEGACY_CHUNKER_VERSION,
            embedder_version="onnx_mini_lm_l6_v2:256",
            chunk_count=None,
            status="stored",
        )

    result = ingest_papers_in_process([p], settings)

    assert result.processed_papers == [p]
    mock_del.assert_called_once_with(["2603.00022_chunk_1", "2603.00022_chunk_2"], mock_coll)


@patch("digest_pipeline.ingest.delete_ids")
@patch("digest_pipeline.ingest.store_chunks", side_effect=VectorStoreError("write failed"))
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest._get_collection")
def test_revision_upsert_failure_preserves_old_chunks_and_ledger(
    mock_get_coll,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_chunk_stats,
    mock_store,
    mock_del,
    make_settings,
    tmp_path,
):
    settings = _settings(make_settings, tmp_path)
    p = _make_paper("2603.00021", abstract="New version")
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_chunk_stats.return_value = ([TextChunk("c0", 0)], 1)

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        ledger.upsert(
            canonical_paper_id="2603.00021",
            storage_paper_id="2603.00021",
            source="arxiv",
            content_fingerprint="abstract:old",
            chunker_version="chonkie_minilm_v2:t220:m250",
            embedder_version="onnx_mini_lm_l6_v2:256",
            chunk_count=4,
            status="stored",
        )

    result = ingest_papers_in_process([p], settings)

    assert result.processed_papers == []
    mock_del.assert_not_called()
    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        rec = ledger.get("2603.00021")
        assert rec.content_fingerprint == "abstract:old"
        assert rec.chunk_count == 4


@patch("digest_pipeline.ingest.store_chunks")
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest.check_existing_papers", return_value={})
@patch("digest_pipeline.ingest._get_collection")
def test_deduplicates_duplicate_canonical_ids_in_batch(
    mock_get_coll,
    mock_check,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_chunk_stats,
    mock_store,
    make_settings,
    tmp_path,
):
    settings = _settings(make_settings, tmp_path)
    p1 = _make_paper("2603.00030v1", abstract="Text")
    p2 = _make_paper("2603.00030v2", abstract="Text")
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_chunk_stats.return_value = ([TextChunk("c0", 0)], 1)

    result = ingest_papers_in_process([p1, p2], settings)

    assert len(result.processed_papers) == 1
    assert mock_store.call_count == 1


@patch("digest_pipeline.ingest.store_unparseable")
@patch("digest_pipeline.ingest.extract_text")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest.check_existing_papers", return_value={})
@patch("digest_pipeline.ingest._get_collection")
def test_consecutive_unparseable_papers_do_not_trigger_fail_fast(
    mock_get_coll,
    mock_check,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_extract,
    mock_store_unp,
    make_settings,
    tmp_path,
):
    settings = _settings(make_settings, tmp_path)
    papers = []
    for i in range(6):
        pdf = tmp_path / f"scan_{i}.pdf"
        pdf.write_bytes(f"scan-{i}".encode())
        papers.append(_make_paper(f"2603.0010{i}", pdf_path=pdf))

    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.0] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_extract.side_effect = lambda path, pid: ExtractionResult(pid, "", False)

    result = ingest_papers_in_process(papers, settings)

    assert result.processed_papers == []
    assert result.stats.unparseable == 6
    assert mock_store_unp.call_count == 6


@patch("digest_pipeline.ingest.store_chunks", side_effect=VectorStoreError("boom"))
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest.check_existing_papers", return_value={})
@patch("digest_pipeline.ingest._get_collection")
def test_fail_fast_drains_full_queue_without_deadlock(
    mock_get_coll,
    mock_check,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_chunk_stats,
    mock_store,
    make_settings,
    tmp_path,
    caplog,
):
    settings = _settings(
        make_settings, tmp_path, pipeline_ingest_workers=2, pipeline_ingest_queue_size=1
    )
    papers = [_make_paper(f"2603.002{i:02d}", abstract=f"Text {i}") for i in range(15)]
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_chunk_stats.return_value = ([TextChunk("c0", 0)], 1)

    t0 = time.monotonic()
    with caplog.at_level(logging.CRITICAL, logger="digest_pipeline.ingest"):
        result = ingest_papers_in_process(papers, settings)
    elapsed = time.monotonic() - t0

    assert elapsed < 5.0
    assert result.processed_papers == []
    assert result.stats.failed >= 5
    assert any("5 consecutive" in r.message for r in caplog.records)


def test_paper_json_roundtrip(tmp_path):
    pdf = tmp_path / "p.pdf"
    p = _make_paper("2603.00500", pdf_path=pdf)
    p.categories = ["cs.AI", "cs.LG"]
    p.upvotes = 42
    p.fields_of_study = ["Computer Science"]

    restored = _deserialize_paper(_serialize_paper(p))
    assert restored == p


@patch("digest_pipeline.ingest_worker.subprocess.run")
def test_ingest_papers_subprocess_maps_ids_back_to_original_papers(
    mock_run, make_settings, tmp_path
):
    p1 = _make_paper("2603.00501", pdf_path=tmp_path / "1.pdf")
    p2 = _make_paper("2603.00502", pdf_path=tmp_path / "2.pdf")
    settings = _settings(make_settings, tmp_path, pipeline_ingest_subprocess=True)

    def _fake_worker(cmd, check=False):
        out_idx = cmd.index("--output") + 1
        out_path = Path(cmd[out_idx])
        out_path.write_text(json.dumps({"processed_paper_ids": ["2603.00501"], "stats": {}}))
        return subprocess.CompletedProcess(cmd, 0)

    mock_run.side_effect = _fake_worker

    result = ingest_papers_subprocess([p1, p2], settings)
    assert result == [p1]
    assert result[0] is p1  # exact object reference & pdf_path preserved


@patch("digest_pipeline.ingest_worker.subprocess.run")
def test_ingest_papers_subprocess_exits_1_on_chroma_error_code_2(mock_run, make_settings, tmp_path):
    p1 = _make_paper("2603.00503")
    settings = _settings(make_settings, tmp_path, pipeline_ingest_subprocess=True)
    mock_run.return_value = subprocess.CompletedProcess([], EXIT_CHROMA_ERROR)

    with pytest.raises(SystemExit) as exc_info:
        ingest_papers([p1], settings)
    assert exc_info.value.code == 1


@patch("digest_pipeline.ingest.store_unparseable")
@patch("digest_pipeline.ingest.store_chunks", side_effect=VectorStoreError("store broken"))
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest.extract_text")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest.check_existing_papers", return_value={})
@patch("digest_pipeline.ingest._get_collection")
def test_unparseable_paper_does_not_reset_consecutive_failures(
    mock_get_coll,
    mock_check,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_extract,
    mock_chunk_stats,
    mock_store,
    mock_store_unp,
    make_settings,
    tmp_path,
    caplog,
):
    settings = _settings(make_settings, tmp_path, pipeline_ingest_workers=1)
    # 3 failing ready papers, then 1 unparseable PDF, then 2 failing ready papers, then 3 more ->
    # unparseable must NOT reset the streak, so fail-fast triggers at failure #5 (not #8).
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"scan")
    papers = [
        _make_paper("2603.00601", abstract="t1"),
        _make_paper("2603.00602", abstract="t2"),
        _make_paper("2603.00603", abstract="t3"),
        _make_paper("2603.00604", pdf_path=pdf),
        _make_paper("2603.00605", abstract="t5"),
        _make_paper("2603.00606", abstract="t6"),
        _make_paper("2603.00607", abstract="t7"),
        _make_paper("2603.00608", abstract="t8"),
    ]
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_extract.return_value = ExtractionResult("2603.00604", "", False)
    mock_chunk_stats.return_value = ([TextChunk("c0", 0)], 1)

    with caplog.at_level(logging.CRITICAL, logger="digest_pipeline.ingest"):
        result = ingest_papers_in_process(papers, settings)

    assert result.stats.failed == 5
    assert any("5 consecutive" in r.message for r in caplog.records)


@patch("digest_pipeline.ingest_worker.subprocess.run")
def test_ingest_papers_subprocess_redacts_secrets_from_manifest(mock_run, make_settings, tmp_path):
    p1 = _make_paper("2603.00701")
    settings = _settings(
        make_settings,
        tmp_path,
        pipeline_ingest_subprocess=True,
        llm_api_key="super-secret-llm-key",
        smtp_password="super-secret-smtp-pw",
        huggingface_token="hf-secret-token",
        openalex_api_key="oa-secret-key",
    )
    captured_input = {}

    def _fake_worker(cmd, check=False):
        in_path = Path(cmd[cmd.index("--input") + 1])
        out_path = Path(cmd[cmd.index("--output") + 1])
        captured_input["payload"] = json.loads(in_path.read_text(encoding="utf-8"))
        out_path.write_text(json.dumps({"processed_paper_ids": ["2603.00701"], "stats": {}}))
        return subprocess.CompletedProcess(cmd, 0)

    mock_run.side_effect = _fake_worker

    ingest_papers_subprocess([p1], settings)

    serialized = captured_input["payload"]["settings"]
    assert serialized["llm_api_key"] == ""
    assert serialized["smtp_password"] == ""
    assert serialized["huggingface_token"] == ""
    assert serialized["openalex_api_key"] == ""


@patch("digest_pipeline.ingest.active_partition_name", return_value="2026-12")
@patch("digest_pipeline.ingest.store_chunks")
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest.check_existing_papers", return_value={})
@patch("digest_pipeline.ingest._get_collection")
def test_partitioned_ingestion_routes_to_monthly_dir_and_records_partition(
    mock_get_coll,
    mock_check,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_chunk_stats,
    mock_store,
    mock_part_name,
    make_settings,
    tmp_path,
):
    settings = _settings(make_settings, tmp_path, chroma_partitioning_enabled=True)
    p = _make_paper("2612.00801", abstract="Partitioned text")
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_chunk_stats.return_value = ([TextChunk("c0", 0)], 1)

    result = ingest_papers_in_process([p], settings)

    assert result.processed_papers == [p]
    expected_dir = (tmp_path / "chromadb_partitions").resolve() / "2026-12"
    mock_get_coll.assert_called_once_with(settings, persist_dir=expected_dir)
    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        rec = ledger.get("2612.00801")
        assert rec is not None
        assert rec.partition == "2026-12"


@patch("digest_pipeline.ingest.active_partition_name", return_value="2027-01")
@patch("digest_pipeline.ingest.delete_ids")
@patch("digest_pipeline.ingest.store_chunks")
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest._get_collection")
def test_cross_month_revision_deletes_from_prior_monthly_partition(
    mock_get_coll,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_chunk_stats,
    mock_store,
    mock_del,
    mock_part_name,
    make_settings,
    tmp_path,
):
    settings = _settings(make_settings, tmp_path, chroma_partitioning_enabled=True)
    prior_dir = (tmp_path / "chromadb_partitions").resolve() / "2026-12"
    prior_dir.mkdir(parents=True)
    active_coll, prior_coll = MagicMock(), MagicMock()
    mock_get_coll.side_effect = [active_coll, prior_coll]

    p = _make_paper("2612.00802", abstract="Revised in Jan")
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_chunk_stats.return_value = ([TextChunk("c0", 0)], 1)

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        ledger.upsert(
            canonical_paper_id="2612.00802",
            storage_paper_id="2612.00802",
            source="arxiv",
            content_fingerprint="abstract:old",
            chunker_version="chonkie_minilm_v2:t220:m250",
            embedder_version="onnx_mini_lm_l6_v2:256",
            chunk_count=3,
            status="stored",
            partition="2026-12",
        )

    result = ingest_papers_in_process([p], settings)

    assert result.processed_papers == [p]
    mock_del.assert_called_once_with(
        ["2612.00802_chunk_0", "2612.00802_chunk_1", "2612.00802_chunk_2"],
        prior_coll,
    )
    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        assert ledger.get("2612.00802").partition == "2027-01"


@patch("digest_pipeline.ingest.active_partition_name", return_value="2026-12")
@patch("digest_pipeline.ingest.delete_ids")
@patch("digest_pipeline.ingest.store_chunks")
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest._get_collection")
def test_legacy_partition_revision_never_opens_legacy(
    mock_get_coll,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_chunk_stats,
    mock_store,
    mock_del,
    mock_part_name,
    make_settings,
    tmp_path,
):
    settings = _settings(make_settings, tmp_path, chroma_partitioning_enabled=True)
    p = _make_paper("2612.00803", abstract="Revised legacy paper")
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_chunk_stats.return_value = ([TextChunk("c0", 0)], 1)

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        ledger.upsert(
            canonical_paper_id="2612.00803",
            storage_paper_id="2612.00803",
            source="arxiv",
            content_fingerprint="abstract:old",
            chunker_version="chonkie_minilm_v2:t220:m250",
            embedder_version="onnx_mini_lm_l6_v2:256",
            chunk_count=5,
            status="stored",
            partition="legacy",
        )

    result = ingest_papers_in_process([p], settings)

    assert result.processed_papers == [p]
    # Only the active monthly partition was opened; legacy was never opened or deleted from.
    assert mock_get_coll.call_count == 1
    mock_del.assert_not_called()
    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        assert ledger.get("2612.00803").partition == "2026-12"


@patch("digest_pipeline.ingest.active_partition_name", return_value="2027-01")
@patch("digest_pipeline.ingest.delete_ids", side_effect=RuntimeError("prior disk busy"))
@patch("digest_pipeline.ingest.store_chunks")
@patch("digest_pipeline.ingest.chunk_text_with_stats")
@patch("digest_pipeline.ingest._get_chunker")
@patch("digest_pipeline.ingest.get_minilm_token_counter")
@patch("digest_pipeline.ingest.PersistentMiniLMEmbedder")
@patch("digest_pipeline.ingest._get_collection")
def test_cross_month_revision_prior_delete_error_still_commits_new_partition(
    mock_get_coll,
    mock_emb_cls,
    mock_tok,
    mock_chunker,
    mock_chunk_stats,
    mock_store,
    mock_del,
    mock_part_name,
    make_settings,
    tmp_path,
):
    settings = _settings(make_settings, tmp_path, chroma_partitioning_enabled=True)
    prior_dir = (tmp_path / "chromadb_partitions").resolve() / "2026-12"
    prior_dir.mkdir(parents=True)
    mock_get_coll.side_effect = [MagicMock(), MagicMock()]

    p = _make_paper("2612.00804", abstract="Revised despite prior busy")
    mock_emb = MagicMock()
    mock_emb.warmup.return_value = 0.01
    mock_emb.embed.return_value = [[0.1] * 384]
    mock_emb_cls.return_value = mock_emb
    mock_chunk_stats.return_value = ([TextChunk("c0", 0)], 1)

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        ledger.upsert(
            canonical_paper_id="2612.00804",
            storage_paper_id="2612.00804",
            source="arxiv",
            content_fingerprint="abstract:old",
            chunker_version="chonkie_minilm_v2:t220:m250",
            embedder_version="onnx_mini_lm_l6_v2:256",
            chunk_count=2,
            status="stored",
            partition="2026-12",
        )

    result = ingest_papers_in_process([p], settings)

    assert result.processed_papers == [p]
    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        assert ledger.get("2612.00804").partition == "2027-01"
