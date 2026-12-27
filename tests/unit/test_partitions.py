from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from digest_pipeline.ingestion_ledger import IngestionLedger
from digest_pipeline.partitions import (
    LEGACY_PARTITION,
    active_partition_name,
    list_partitions,
    partition_path,
    search_partitions,
)


def test_active_partition_name_utc():
    dt = datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)
    assert active_partition_name(dt) == "2026-12"


def test_partition_path_valid_and_legacy(make_settings, tmp_path):
    settings = make_settings(chroma_persist_dir=tmp_path / "chromadb")
    assert partition_path(LEGACY_PARTITION, settings) == tmp_path / "chromadb"
    assert (
        partition_path("2026-12", settings)
        == (tmp_path / "chromadb_partitions").resolve() / "2026-12"
    )


@pytest.mark.parametrize("bad", ["../etc", "2026-13", "2026-00", "2026/12", "", "2026-1"])
def test_partition_path_rejects_invalid_and_traversal_names(bad, make_settings, tmp_path):
    settings = make_settings(chroma_persist_dir=tmp_path / "chromadb")
    with pytest.raises(ValueError, match="Invalid partition name"):
        partition_path(bad, settings)


def test_partition_path_rejects_trailing_newline(make_settings, tmp_path):
    settings = make_settings(chroma_persist_dir=tmp_path / "chromadb")
    with pytest.raises(ValueError, match="Invalid partition name"):
        partition_path("2026-12\n", settings)


def test_list_partitions_newest_first_ignores_junk_and_handles_legacy(make_settings, tmp_path):
    legacy = tmp_path / "chromadb"
    legacy.mkdir()
    parts_dir = tmp_path / "chromadb_partitions"
    (parts_dir / "2026-10").mkdir(parents=True)
    (parts_dir / "2026-12").mkdir()
    (parts_dir / "2026-11").mkdir()
    (parts_dir / "not-a-month").mkdir()
    (parts_dir / "2026-09.txt").write_text("file")

    settings = make_settings(chroma_persist_dir=legacy)
    assert list_partitions(settings) == ["2026-12", "2026-11", "2026-10"]
    assert list_partitions(settings, include_legacy=True) == [
        "2026-12",
        "2026-11",
        "2026-10",
        LEGACY_PARTITION,
    ]


@patch("digest_pipeline.partitions._get_collection")
def test_search_partitions_merges_by_distance_and_filters_stale_legacy_revisions(
    mock_get_coll, make_settings, tmp_path
):
    legacy = tmp_path / "chromadb"
    legacy.mkdir()
    (tmp_path / "chromadb_partitions" / "2026-12").mkdir(parents=True)
    ledger_path = tmp_path / "ledger.db"
    settings = make_settings(
        chroma_persist_dir=legacy,
        ingestion_ledger_path=ledger_path,
    )

    with IngestionLedger(ledger_path) as ledger:
        ledger.upsert(
            canonical_paper_id="2612.00001",
            storage_paper_id="2612.00001",
            source="arxiv",
            content_fingerprint="pdf:rev",
            chunker_version="v2",
            embedder_version="e1",
            chunk_count=1,
            status="stored",
            partition="2026-12",
        )

    coll_dec = MagicMock()
    coll_dec.count.return_value = 2
    coll_dec.query.return_value = {
        "ids": [["2612.00001_chunk_0", "2612.00002_chunk_0"]],
        "documents": [["Revised text", "Dec paper two"]],
        "metadatas": [[{"source": "arxiv"}, {"source": "arxiv"}]],
        "distances": [[0.25, 0.40]],
    }
    coll_legacy = MagicMock()
    coll_legacy.count.return_value = 2
    coll_legacy.query.return_value = {
        "ids": [["2612.00001_chunk_0", "2501.00099_chunk_0"]],
        "documents": [["Stale legacy text", "Old unique paper"]],
        "metadatas": [[{"source": "arxiv"}, {"source": "arxiv"}]],
        "distances": [[0.10, 0.15]],
    }
    mock_get_coll.side_effect = [coll_dec, coll_legacy]

    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [np.zeros(384, dtype=np.float32)]

    hits = search_partitions(
        "transformers",
        settings,
        n_results=5,
        include_legacy=True,
        embedder=mock_embedder,
    )

    mock_embedder.embed.assert_called_once_with(["transformers"])
    # Stale legacy hit for 2612.00001 (distance 0.10) must be filtered out because ledger says 2026-12
    assert [(h.doc_id, h.partition) for h in hits] == [
        ("2501.00099_chunk_0", LEGACY_PARTITION),
        ("2612.00001_chunk_0", "2026-12"),
        ("2612.00002_chunk_0", "2026-12"),
    ]


@patch("digest_pipeline.partitions._get_collection")
def test_search_partitions_skips_empty_and_caps_n_results(mock_get_coll, make_settings, tmp_path):
    (tmp_path / "chromadb_partitions" / "2026-12").mkdir(parents=True)
    (tmp_path / "chromadb_partitions" / "2026-11").mkdir(parents=True)
    settings = make_settings(
        chroma_persist_dir=tmp_path / "chromadb",
        ingestion_ledger_path=tmp_path / "missing_ledger.db",
    )

    empty_coll = MagicMock()
    empty_coll.count.return_value = 0
    small_coll = MagicMock()
    small_coll.count.return_value = 2
    small_coll.query.return_value = {
        "ids": [["p1_chunk_0", "p2_chunk_0"]],
        "documents": [["doc1", "doc2"]],
        "metadatas": [[{"source": "arxiv"}, {"source": "arxiv"}]],
        "distances": [[0.3, 0.2]],
    }
    mock_get_coll.side_effect = [empty_coll, small_coll]

    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [np.zeros(384, dtype=np.float32)]

    hits = search_partitions("attention", settings, n_results=10, embedder=mock_embedder)

    empty_coll.query.assert_not_called()
    assert small_coll.query.call_args.kwargs["n_results"] == 2
    assert [h.doc_id for h in hits] == ["p2_chunk_0", "p1_chunk_0"]


def test_search_partitions_returns_empty_for_blank_query_or_non_positive_limit(
    make_settings, tmp_path
):
    (tmp_path / "chromadb_partitions" / "2026-12").mkdir(parents=True)
    settings = make_settings(chroma_persist_dir=tmp_path / "chromadb")
    mock_embedder = MagicMock()

    assert search_partitions("   ", settings, embedder=mock_embedder) == []
    assert search_partitions("attention", settings, n_results=0, embedder=mock_embedder) == []
    assert search_partitions("attention", settings, n_results=-1, embedder=mock_embedder) == []
    mock_embedder.embed.assert_not_called()


def test_search_partitions_returns_empty_when_no_partitions_exist(make_settings, tmp_path):
    settings = make_settings(chroma_persist_dir=tmp_path / "chromadb")
    mock_embedder = MagicMock()

    assert search_partitions("attention", settings, embedder=mock_embedder) == []
    mock_embedder.embed.assert_not_called()


def test_search_partitions_validates_explicit_partitions(make_settings, tmp_path):
    settings = make_settings(chroma_persist_dir=tmp_path / "chromadb")
    mock_embedder = MagicMock()

    with pytest.raises(ValueError, match="Invalid partition name"):
        search_partitions(
            "attention",
            settings,
            partitions=["../escape"],
            embedder=mock_embedder,
        )
    mock_embedder.embed.assert_not_called()


@patch("digest_pipeline.partitions._get_collection")
def test_search_partitions_dedups_duplicate_doc_id_without_ledger_and_forwards_where(
    mock_get_coll, make_settings, tmp_path
):
    (tmp_path / "chromadb_partitions" / "2026-12").mkdir(parents=True)
    (tmp_path / "chromadb_partitions" / "2026-11").mkdir(parents=True)
    settings = make_settings(
        chroma_persist_dir=tmp_path / "chromadb",
        ingestion_ledger_path=tmp_path / "missing_ledger.db",
    )

    coll_dec = MagicMock()
    coll_dec.count.return_value = 1
    coll_dec.query.return_value = {
        "ids": [["2612.00001_chunk_0"]],
        "documents": [["Newest version"]],
        "metadatas": [[{"source": "arxiv"}]],
        "distances": [[0.4]],
    }
    coll_nov = MagicMock()
    coll_nov.count.return_value = 1
    coll_nov.query.return_value = {
        "ids": [["2612.00001_chunk_0"]],
        "documents": [["Older version"]],
        "metadatas": [[{"source": "arxiv"}]],
        "distances": [[0.1]],
    }
    mock_get_coll.side_effect = [coll_dec, coll_nov]

    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [np.zeros(384, dtype=np.float32)]

    where_filter = {"source": "arxiv"}
    hits = search_partitions(
        "diffusion",
        settings,
        n_results=5,
        where=where_filter,
        embedder=mock_embedder,
    )

    assert coll_dec.query.call_args.kwargs["where"] == where_filter
    assert coll_nov.query.call_args.kwargs["where"] == where_filter
    assert [(h.doc_id, h.partition, h.document) for h in hits] == [
        ("2612.00001_chunk_0", "2026-12", "Newest version")
    ]
