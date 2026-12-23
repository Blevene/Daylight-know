"""Tests for the persistent MiniLM ONNX embedder and unpadded token counter."""

from unittest.mock import MagicMock, patch

import numpy as np

from digest_pipeline.embedder import (
    EMBEDDER_VERSION,
    PersistentMiniLMEmbedder,
    get_minilm_token_counter,
)


@patch("digest_pipeline.embedder.ONNXMiniLM_L6_V2")
def test_persistent_embedder_reuses_single_instance(mock_ef_cls):
    mock_ef = MagicMock()
    mock_ef.side_effect = lambda docs: [np.zeros(384, dtype=np.float32) for _ in docs]
    mock_ef_cls.return_value = mock_ef

    embedder = PersistentMiniLMEmbedder()
    setup_s = embedder.warmup()
    v1 = embedder.embed(["chunk one", "chunk two"])
    v2 = embedder.embed(["chunk three"])

    assert setup_s >= 0.0
    assert len(v1) == 2
    assert len(v2) == 1
    mock_ef_cls.assert_called_once()
    mock_ef._download_model_if_not_exists.assert_called_once()
    assert mock_ef.call_count == 3  # warmup + 2 embed calls


@patch("digest_pipeline.embedder.ONNXMiniLM_L6_V2")
def test_persistent_embedder_empty_input_returns_empty(mock_ef_cls):
    mock_ef = MagicMock()
    mock_ef_cls.return_value = mock_ef

    embedder = PersistentMiniLMEmbedder()
    assert embedder.embed([]) == []
    mock_ef.assert_not_called()
    assert EMBEDDER_VERSION == "onnx_mini_lm_l6_v2:256"


@patch("digest_pipeline.embedder.Tokenizer.from_file")
@patch("digest_pipeline.embedder.ONNXMiniLM_L6_V2")
def test_get_minilm_token_counter_disables_padding_and_truncation(mock_ef_cls, mock_from_file):
    import digest_pipeline.embedder as mod

    mod._token_counter = None
    mock_tok = MagicMock()
    mock_tok.encode.return_value = MagicMock(ids=[1, 2, 3, 4])
    mock_from_file.return_value = mock_tok

    counter_a = get_minilm_token_counter()
    counter_b = get_minilm_token_counter()

    assert counter_a is counter_b
    assert counter_a("hello world") == 4
    mock_tok.no_padding.assert_called_once()
    mock_tok.no_truncation.assert_called_once()
    mock_tok.encode.assert_called_once_with("hello world", add_special_tokens=False)
    mod._token_counter = None
