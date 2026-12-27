"""Tests for vectorstore collection parameter passthrough."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from digest_pipeline.chunker import TextChunk
from digest_pipeline.fetcher import Paper
from digest_pipeline.vectorstore import (
    _get_collection,
    check_existing_papers,
    delete_ids,
    store_chunks,
    store_unparseable,
)


def _make_paper(**overrides) -> Paper:
    defaults = {
        "paper_id": "2401.00001",
        "title": "Test",
        "authors": ["Alice"],
        "abstract": "Abstract.",
        "url": "https://arxiv.org/abs/2401.00001",
        "published": datetime(2025, 1, 15, tzinfo=timezone.utc),
        "source": "arxiv",
        "pdf_path": None,
    }
    defaults.update(overrides)
    return Paper(**defaults)


@patch("digest_pipeline.vectorstore._get_collection")
def test_store_chunks_uses_passed_collection(mock_get_coll, make_settings):
    """When a collection is passed, _get_collection should NOT be called."""
    mock_coll = MagicMock()
    chunks = [TextChunk(text="hello", chunk_index=0)]

    store_chunks(_make_paper(), chunks, make_settings(), collection=mock_coll)

    mock_get_coll.assert_not_called()
    mock_coll.upsert.assert_called_once()


@patch("digest_pipeline.vectorstore._get_collection")
def test_store_chunks_falls_back_to_get_collection(mock_get_coll, make_settings):
    """Without a collection param, _get_collection is called as before."""
    mock_coll = MagicMock()
    mock_get_coll.return_value = mock_coll
    chunks = [TextChunk(text="hello", chunk_index=0)]

    store_chunks(_make_paper(), chunks, make_settings())

    mock_get_coll.assert_called_once()
    mock_coll.upsert.assert_called_once()


@patch("digest_pipeline.vectorstore._get_collection")
def test_store_unparseable_uses_passed_collection(mock_get_coll, make_settings):
    """When a collection is passed, _get_collection should NOT be called."""
    mock_coll = MagicMock()

    store_unparseable(_make_paper(), make_settings(), collection=mock_coll)

    mock_get_coll.assert_not_called()
    mock_coll.upsert.assert_called_once()


def test_store_chunks_passes_explicit_embeddings(make_settings):
    mock_coll = MagicMock()
    chunks = [TextChunk(text="a", chunk_index=0), TextChunk(text="b", chunk_index=1)]
    embs = [[0.1] * 384, [0.2] * 384]

    store_chunks(_make_paper(), chunks, make_settings(), collection=mock_coll, embeddings=embs)

    kwargs = mock_coll.upsert.call_args.kwargs
    assert kwargs["embeddings"] == embs


def test_store_unparseable_passes_explicit_embeddings(make_settings):
    mock_coll = MagicMock()
    embs = [[0.5] * 384]

    store_unparseable(_make_paper(), make_settings(), collection=mock_coll, embeddings=embs)

    kwargs = mock_coll.upsert.call_args.kwargs
    assert kwargs["embeddings"] == embs


def test_check_existing_papers_batches_and_prefers_stored():
    mock_coll = MagicMock()
    mock_coll.get.side_effect = [
        {"ids": ["p1_chunk_0", "p1_unparseable", "p2_unparseable"]},
        {"ids": ["p3_chunk_0"]},
    ]

    found = check_existing_papers(["p1", "p2", "p3"], mock_coll, batch_size=2)

    assert found == {"p1": "stored", "p2": "unparseable", "p3": "stored"}
    assert mock_coll.get.call_count == 2
    for call in mock_coll.get.call_args_list:
        assert call.kwargs["include"] == []


def test_delete_ids_skips_empty_and_deletes_non_empty():
    mock_coll = MagicMock()
    delete_ids([], mock_coll)
    mock_coll.delete.assert_not_called()

    delete_ids(["p1_chunk_2", "p1_chunk_3"], mock_coll)
    mock_coll.delete.assert_called_once_with(ids=["p1_chunk_2", "p1_chunk_3"])


@patch("digest_pipeline.vectorstore.chromadb.PersistentClient")
def test_get_collection_uses_explicit_persist_dir(mock_client_cls, make_settings, tmp_path):
    custom_dir = tmp_path / "chromadb_partitions" / "2026-12"
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client

    _get_collection(make_settings(chroma_persist_dir=tmp_path / "legacy"), persist_dir=custom_dir)

    assert custom_dir.is_dir()
    mock_client_cls.assert_called_once_with(path=str(custom_dir))
    mock_client.get_or_create_collection.assert_called_once_with(name="research_digest")
