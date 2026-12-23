"""Persistent ONNX MiniLM-L6-v2 embedder and unpadded WordPiece token counter.

ChromaDB 1.5.1's ``DefaultEmbeddingFunction.__call__`` constructs a fresh
``ONNXMiniLM_L6_V2`` instance on every call, reloading the ONNX Runtime session
and tokenizer each time.  ``PersistentMiniLMEmbedder`` holds one warmed
``ONNXMiniLM_L6_V2`` instance for the full ingestion run and computes explicit
384-dim L2-normalized ``float32`` embeddings identical to Chroma's default path.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

EMBEDDER_VERSION = "onnx_mini_lm_l6_v2:256"

_token_counter_lock = threading.Lock()
_token_counter: Callable[[str], int] | None = None


class PersistentMiniLMEmbedder:
    """Single reusable ``ONNXMiniLM_L6_V2`` session for explicit Chroma upserts."""

    def __init__(self, preferred_providers: list[str] | None = None) -> None:
        self._ef = ONNXMiniLM_L6_V2(preferred_providers=preferred_providers)

    def warmup(self) -> float:
        """Download (if needed) and warm up the ONNX inference session.

        Returns the elapsed setup duration in seconds.
        """
        t0 = time.monotonic()
        self._ef._download_model_if_not_exists()
        self._ef(["warmup"])
        elapsed = time.monotonic() - t0
        logger.info("Warmed ONNXMiniLM_L6_V2 session in %.3fs.", elapsed)
        return elapsed

    def embed(self, documents: list[str]) -> list[np.ndarray]:
        """Return 384-dim float32 embeddings for *documents*."""
        if not documents:
            return []
        return list(self._ef(documents))


def get_minilm_token_counter() -> Callable[[str], int]:
    """Return a cached, thread-safe unpadded MiniLM WordPiece token counter.

    Unlike ``ONNXMiniLM_L6_V2.tokenizer`` (which pads and truncates every input
    to 256 tokens), this loads a separate ``Tokenizer`` instance with padding
    and truncation disabled so chunk lengths reflect true token counts.
    """
    global _token_counter
    if _token_counter is not None:
        return _token_counter

    with _token_counter_lock:
        if _token_counter is None:
            tokenizer_path = (
                Path(str(ONNXMiniLM_L6_V2.DOWNLOAD_PATH))
                / str(ONNXMiniLM_L6_V2.EXTRACTED_FOLDER_NAME)
                / "tokenizer.json"
            )
            if not tokenizer_path.exists():
                ONNXMiniLM_L6_V2()._download_model_if_not_exists()

            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            tokenizer.no_padding()
            tokenizer.no_truncation()

            def _count(text: str) -> int:
                if not text:
                    return 0
                return len(tokenizer.encode(text, add_special_tokens=False).ids)

            _token_counter = _count

    return _token_counter
