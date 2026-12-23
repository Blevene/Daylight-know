"""Semantic text chunking via Chonkie with MiniLM token-window normalization.

EARS coverage
─────────────
- Ubiquitous 2.1-2: use Chonkie ``SemanticChunker`` for semantic-boundary
  segmentation.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass

from chonkie import SemanticChunker
from chonkie.embeddings.model2vec import Model2VecEmbeddings
from model2vec import StaticModel

from digest_pipeline.embedder import get_minilm_token_counter

logger = logging.getLogger(__name__)

_EMBEDDING_MODEL = "minishlab/potion-base-32M"
DEFAULT_TARGET_TOKENS = 220
DEFAULT_MAX_TOKENS = 250

_SECTION_KEYWORDS = (
    r"(?:abstract|introduction|background|related\s+work|preliminaries|"
    r"methodology|methods?|approach|experiments?|evaluation|results?|"
    r"discussion|limitations?|conclusions?|acknowledgments?|references|appendix)"
)
_EXPLICIT_HEADING_RE = re.compile(
    rf"^(?:#{{1,6}}\s+\S|(?:\d+(?:\.\d+)*\.?\s+|(?:[IVXLCDM]+)\.\s+){_SECTION_KEYWORDS}\b)",
    re.IGNORECASE,
)
_BARE_HEADING_RE = re.compile(
    rf"^{_SECTION_KEYWORDS}(?:\s*[:\-–—]?\s*(?:[A-Za-z0-9&/\-]+\s*){{0,3}})?$",
    re.IGNORECASE,
)
_MAX_BARE_HEADING_CHARS = 60
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Module-level singleton — avoids re-downloading the embedding model on every call.
_chunker_lock = threading.Lock()
_chunker: SemanticChunker | None = None


def _get_chunker() -> SemanticChunker:
    global _chunker
    if _chunker is not None:
        return _chunker
    with _chunker_lock:
        if _chunker is None:  # double-checked locking
            static_model = StaticModel.from_pretrained(_EMBEDDING_MODEL, force_download=False)
            embeddings = Model2VecEmbeddings(model=static_model)
            _chunker = SemanticChunker(
                embedding_model=embeddings,
                threshold=0.8,
                chunk_size=2048,
                similarity_window=3,
                skip_window=0,
            )
    return _chunker


def chunker_version(
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Return a version tag identifying the active chunker and token budget."""
    return f"chonkie_minilm_v2:t{target_tokens}:m{max_tokens}"


@dataclass
class TextChunk:
    """A single semantically-bounded text chunk."""

    text: str
    chunk_index: int


def _is_section_heading(text: str) -> bool:
    """Return True if the first non-empty line of *text* looks like a section heading."""
    first_line = text.lstrip().partition("\n")[0].strip() if text.strip() else ""
    if not first_line:
        return False
    if _EXPLICIT_HEADING_RE.match(first_line):
        return True
    if len(first_line) > _MAX_BARE_HEADING_CHARS or first_line.endswith((".", "!", "?")):
        return False
    return bool(_BARE_HEADING_RE.match(first_line))


def _slice_by_chars(
    text: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    """Split a single unspaced token by character slices fitting within *max_tokens*."""
    pieces: list[str] = []
    remaining = text
    while remaining:
        if token_counter(remaining) <= max_tokens:
            pieces.append(remaining)
            break
        lo, hi = 1, len(remaining)
        best = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if token_counter(remaining[:mid]) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        pieces.append(remaining[:best])
        remaining = remaining[best:]
    return pieces


def _pack_units(
    units: list[str],
    sep: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
    fallback_split: Callable[[str], list[str]],
) -> list[str]:
    """Greedily pack *units* joined by *sep* without exceeding *max_tokens*."""
    out: list[str] = []
    buf = ""
    for raw_unit in units:
        unit = raw_unit.strip()
        if not unit:
            continue
        if token_counter(unit) > max_tokens:
            if buf:
                out.append(buf)
                buf = ""
            out.extend(fallback_split(unit))
            continue
        if not buf:
            buf = unit
        else:
            candidate = f"{buf}{sep}{unit}"
            if token_counter(candidate) <= max_tokens:
                buf = candidate
            else:
                out.append(buf)
                buf = unit
    if buf:
        out.append(buf)
    return out


def _split_oversized(
    text: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[str]:
    """Recursively split *text* so every emitted piece has <= *max_tokens* tokens."""
    if token_counter(text) <= max_tokens:
        return [text]

    def _by_words(s: str) -> list[str]:
        words = s.split()
        if len(words) <= 1:
            return _slice_by_chars(s, max_tokens, token_counter)
        return _pack_units(
            words,
            " ",
            max_tokens,
            token_counter,
            lambda w: _slice_by_chars(w, max_tokens, token_counter),
        )

    def _by_lines(s: str) -> list[str]:
        lines = s.split("\n")
        if len(lines) <= 1:
            return _by_words(s)
        return _pack_units(lines, "\n", max_tokens, token_counter, _by_words)

    def _by_sentences(s: str) -> list[str]:
        sentences = _SENTENCE_SPLIT_RE.split(s)
        if len(sentences) <= 1:
            return _by_lines(s)
        return _pack_units(sentences, " ", max_tokens, token_counter, _by_lines)

    paragraphs = text.split("\n\n")
    if len(paragraphs) <= 1:
        return _by_sentences(text)
    return _pack_units(paragraphs, "\n\n", max_tokens, token_counter, _by_sentences)


def normalize_chunks(
    raw_texts: list[str],
    *,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    token_counter: Callable[[str], int],
) -> list[str]:
    """Normalize raw semantic spans to fit MiniLM's token window.

    1. Drop empty/whitespace spans.
    2. Split spans exceeding *max_tokens* so nothing is silently truncated.
    3. Merge adjacent short spans up to *target_tokens*, respecting section headings.
    """
    pieces: list[str] = []
    for raw in raw_texts:
        cleaned = raw.strip()
        if not cleaned:
            continue
        if token_counter(cleaned) > max_tokens:
            pieces.extend(_split_oversized(cleaned, max_tokens, token_counter))
        else:
            pieces.append(cleaned)

    if not pieces:
        return []

    merged: list[str] = []
    buf = ""
    for piece in pieces:
        if not buf:
            buf = piece
            continue
        if _is_section_heading(piece):
            merged.append(buf)
            buf = piece
            continue
        candidate = f"{buf}\n\n{piece}"
        if token_counter(candidate) <= target_tokens:
            buf = candidate
        else:
            merged.append(buf)
            buf = piece
    if buf:
        merged.append(buf)

    return merged


def chunk_text_with_stats(
    text: str,
    *,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    token_counter: Callable[[str], int] | None = None,
    paper_id: str | None = None,
) -> tuple[list[TextChunk], int]:
    """Split *text* into normalized semantic chunks, returning ``(chunks, raw_count)``."""
    if not text or not text.strip():
        return [], 0

    chunker = _get_chunker()
    raw_chunks = chunker.chunk(text)
    raw_count = len(raw_chunks)

    counter = token_counter if token_counter is not None else get_minilm_token_counter()
    normalized = normalize_chunks(
        [c.text for c in raw_chunks],
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        token_counter=counter,
    )
    chunks = [TextChunk(text=t, chunk_index=idx) for idx, t in enumerate(normalized)]
    if paper_id:
        logger.debug(
            "Paper %s: produced %d semantic chunks (normalized from %d raw).",
            paper_id,
            len(chunks),
            raw_count,
        )
    else:
        logger.info(
            "Produced %d semantic chunks (normalized from %d raw).",
            len(chunks),
            raw_count,
        )
    return chunks, raw_count


def chunk_text(
    text: str,
    *,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    token_counter: Callable[[str], int] | None = None,
    paper_id: str | None = None,
) -> list[TextChunk]:
    """Split *text* into normalized semantic chunks using Chonkie's ``SemanticChunker``."""
    chunks, _ = chunk_text_with_stats(
        text,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        token_counter=token_counter,
        paper_id=paper_id,
    )
    return chunks
