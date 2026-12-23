"""Tests for chunker thread safety."""

import threading
from unittest.mock import MagicMock, patch

from digest_pipeline.chunker import (
    _get_chunker,
    chunk_text_with_stats,
    chunker_version,
    normalize_chunks,
)


@patch("digest_pipeline.chunker.StaticModel.from_pretrained")
@patch("digest_pipeline.chunker.Model2VecEmbeddings")
@patch("digest_pipeline.chunker.SemanticChunker")
def test_get_chunker_concurrent_calls_create_single_instance(
    mock_chunker_cls,
    mock_embeddings_cls,
    mock_model,
):
    """Multiple threads calling _get_chunker() should create only one instance."""
    import digest_pipeline.chunker as mod

    mod._chunker = None  # reset singleton

    mock_model.return_value = MagicMock()
    mock_instance = MagicMock()
    mock_chunker_cls.return_value = mock_instance

    results = []

    def call_get_chunker():
        results.append(_get_chunker())

    threads = [threading.Thread(target=call_get_chunker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 10
    # All threads should get the same instance
    assert all(r is results[0] for r in results)
    # Model should only be loaded once
    mock_model.assert_called_once()

    mod._chunker = None  # cleanup


def _word_count(text: str) -> int:
    return len(text.split()) if text.strip() else 0


def test_chunker_version_format():
    assert chunker_version(220, 250) == "chonkie_minilm_v2:t220:m250"


def test_normalize_chunks_merges_adjacent_short_spans():
    spans = ["Short span one.", "Short span two.", "Short span three.", "   ", ""]
    merged = normalize_chunks(spans, target_tokens=10, max_tokens=15, token_counter=_word_count)
    assert merged == ["Short span one.\n\nShort span two.\n\nShort span three."]


def test_normalize_chunks_preserves_section_boundaries():
    spans = [
        "Background paragraph ending.",
        "2. Methods\nWe propose a new architecture.",
        "Additional method detail.",
    ]
    merged = normalize_chunks(spans, target_tokens=50, max_tokens=60, token_counter=_word_count)
    assert len(merged) == 2
    assert merged[0] == "Background paragraph ending."
    assert merged[1].startswith("2. Methods")
    assert "Additional method detail." in merged[1]


def test_normalize_chunks_splits_oversized_span():
    long_span = " ".join(f"Sentence number {i} has five words." for i in range(40))
    result = normalize_chunks(
        [long_span], target_tokens=20, max_tokens=25, token_counter=_word_count
    )
    assert len(result) > 1
    assert all(_word_count(c) <= 25 for c in result)
    assert "Sentence number 0" in result[0]
    assert "Sentence number 39" in result[-1]


def test_normalize_chunks_splits_unspaced_giant_token():
    # Simulate subword tokenizer where every 4 chars = 1 token
    def char_counter(s: str) -> int:
        return (len(s) + 3) // 4 if s else 0

    giant = "a" * 1000
    result = normalize_chunks([giant], target_tokens=40, max_tokens=50, token_counter=char_counter)
    assert len(result) >= 5
    assert all(char_counter(c) <= 50 for c in result)
    assert "".join(result) == giant


@patch("digest_pipeline.chunker._get_chunker")
def test_chunk_text_with_stats_returns_normalized_and_raw_count(mock_get_chunker):
    mock_chunker = MagicMock()
    mock_chunker.chunk.return_value = [
        MagicMock(text="Alpha beta."),
        MagicMock(text="Gamma delta."),
        MagicMock(text="Epsilon zeta."),
    ]
    mock_get_chunker.return_value = mock_chunker

    chunks, raw_count = chunk_text_with_stats(
        "Alpha beta. Gamma delta. Epsilon zeta.",
        target_tokens=10,
        max_tokens=15,
        token_counter=_word_count,
        paper_id="2603.00001",
    )
    assert raw_count == 3
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0


def test_normalize_chunks_merges_prose_starting_with_section_words():
    spans = [
        "We evaluated the model on three benchmarks.",
        "Results show that our method improves accuracy by 5%.",
        "Experiments demonstrate consistent gains across datasets.",
        "Methods that rely on static graphs underperform here.",
    ]
    merged = normalize_chunks(spans, target_tokens=100, max_tokens=120, token_counter=_word_count)
    assert len(merged) == 1
