# Ingestion Performance & Memory Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate redundant paper re-indexing, eliminate per-call ONNX session recreation, align chunk sizing to MiniLM's 256-token window, release `pypdf` resources before chunking, and isolate ChromaDB ingestion in a short-lived child process so the ~31 GiB HNSW index is reclaimed before ranking and summarization.

**Architecture:** Introduce an independent WAL-mode SQLite ingestion ledger (`ingestion_ledger.py`) checked upfront with lazy ChromaDB open and batched pre-deployment backfill, a persistent warmed `ONNXMiniLM_L6_V2` embedder + unpadded WordPiece token counter (`embedder.py`), token-bounded chunk normalization (`chunker.py`), and a bounded Stage A (extract/chunk pool) → Stage B (single embed/upsert/ledger thread) engine (`ingest.py`) invoked by default through a `subprocess.run` JSON-manifest worker (`ingest_worker.py`).

**Tech Stack:** Python 3.10+, stdlib `sqlite3` / `subprocess` / `queue` / `hashlib` / `concurrent.futures`, `chromadb` 1.5.1, `onnxruntime` 1.23.2, `tokenizers`, `chonkie`, `pypdf` 6.9.2, `pydantic-settings`, `pytest`, `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-23-ingestion-optimization-design.md`

## Global Constraints

- **Preserve final digest output and email formatting:** Zero edits to `emailer.py`, `templates/`, `prompts/`, `ranker.py`, `summarizer.py`, `postprocessor.py`, `PaperAnalysis`, or `send_digest()`.
- **Full ChromaDB collection compatibility:** Keep existing `research_digest` collection, 384-dim `all-MiniLM-L6-v2` L2-normalized `float32` embeddings, `{paper_id}_chunk_{i}` / `{paper_id}_unparseable` IDs, and existing metadata keys untouched. No bulk re-indexing.
- **Forward-only ledger with Chroma backfill on miss:** New papers populate `data/ingestion_ledger.db`; ledger misses probe Chroma in one batch and backfill `chunker_version="legacy"` rows without re-indexing.
- **Preserve digest eligibility & full-pool archiving:** Already-ingested papers (not in `data/seen_papers.json`) stay in `processed_papers` for ranking/digest, and `archive_papers()` receives the full fetched pool with intact `pdf_path`s.
- **Enabled by default with config overrides:** All optimizations enabled by default in `Settings`; no new third-party runtime dependencies.
- **Never touch production `data/` in tests:** Every unit, integration, and e2e test uses `tmp_path` for both ChromaDB and `ingestion_ledger_path`.

## Review Focus

1. **Bounded-queue deadlock on systemic stop:** If Stage B hits 5 consecutive embed/upsert failures while Stage A producers are blocked putting onto a full `queue.Queue`, producers must wake via `put(..., timeout=...)` + `stop_event` and Stage B must drain the queue so workers exit cleanly without hanging (pinned in Task 7: `test_fail_fast_drains_full_queue_without_deadlock`).
2. **Partial revision failure integrity:** If `store_chunks()` raises during a paper revision, obsolete Chroma chunk IDs must NOT be deleted and the SQLite ledger row must NOT be updated (pinned in Task 7: `test_revision_upsert_failure_preserves_old_chunks_and_ledger`).
3. **Pathological unspaced token exceeding `chunk_max_tokens`:** A single 1,000-character unspaced URL/table token must split via character slicing to `<= max_tokens` without infinite recursion (pinned in Task 5: `test_normalize_chunks_splits_unspaced_giant_token`).
4. **Intra-batch duplicate canonical ID:** If the same canonical paper appears twice in one batch (e.g. `2401.00001v1` and `2401.00001v2`), upfront deduplication must process it once without conflicting writes (pinned in Task 7: `test_deduplicates_duplicate_canonical_ids_in_batch`).
5. **Consecutive scanned/unparseable PDFs:** 6 consecutive unparseable PDFs must each be stored/logged as `unparseable` without tripping the 5-consecutive systemic-failure circuit breaker (pinned in Task 7: `test_consecutive_unparseable_papers_do_not_trigger_fail_fast`).

---

## File Structure

- **Create:** `src/digest_pipeline/ingestion_ledger.py` — SQLite WAL ledger, canonical paper ID, content fingerprint, currency check.
- **Create:** `src/digest_pipeline/embedder.py` — `PersistentMiniLMEmbedder` singleton wrapper and unpadded MiniLM WordPiece token counter.
- **Create:** `src/digest_pipeline/ingest.py` — bounded Stage A/B ingestion engine, upfront ledger + Chroma backfill pre-check, obsolete-chunk reconciliation, structured per-paper timing logs.
- **Create:** `src/digest_pipeline/ingest_worker.py` — lightweight (zero Chroma/ONNX/Chonkie top-level imports) subprocess launcher (`ingest_papers`, `ingest_papers_subprocess`) and `python -m digest_pipeline.ingest_worker` CLI entrypoint.
- **Modify:** `src/digest_pipeline/config.py`, `.env.example` — new ingestion subprocess, queue size, ledger path, and chunk token settings.
- **Modify:** `src/digest_pipeline/extractor.py` — `with PdfReader(pdf_path) as reader:` cleanup before returning.
- **Modify:** `src/digest_pipeline/chunker.py` — `normalize_chunks()`, `chunker_version()`, `chunk_text_with_stats()`, updated `chunk_text()`.
- **Modify:** `src/digest_pipeline/vectorstore.py` — optional `embeddings` passthrough on `store_chunks()` / `store_unparseable()`, plus `check_existing_papers()` and `delete_ids()`.
- **Modify:** `src/digest_pipeline/pipeline.py` — delegate `_ingest_papers()` to `ingest.ingest_papers()` and remove top-level ChromaDB/ingestion imports from parent process.
- **Create Tests:** `tests/unit/test_ingestion_ledger.py`, `tests/unit/test_embedder.py`, `tests/unit/test_ingest.py`, `tests/integration/test_ingestion_optimization.py`.
- **Modify Tests:** `tests/unit/test_config.py`, `tests/unit/test_extractor.py`, `tests/unit/test_chunker.py`, `tests/unit/test_vectorstore.py`, `tests/unit/test_pipeline.py`, `tests/e2e/conftest.py`.

---

### Task 1: Configuration Settings & Test Fixture Isolation

**Files:**
- Modify: `src/digest_pipeline/config.py:70-82`
- Modify: `.env.example:40-48`
- Modify: `tests/unit/test_config.py`
- Modify: `tests/e2e/conftest.py:39-57`

**Interfaces:**
- Consumes: none.
- Produces on `Settings`:
  - `pipeline_ingest_subprocess: bool = True`
  - `pipeline_ingest_queue_size: int = 0`
  - `ingestion_ledger_path: Path = Path("./data/ingestion_ledger.db")`
  - `chunk_target_tokens: int = 220`
  - `chunk_max_tokens: int = 250`

- [ ] **Step 1: Write the failing test in `tests/unit/test_config.py`**

```python
from pathlib import Path


def test_ingestion_optimization_defaults():
    s = Settings(
        _env_file=None,
        llm_api_key="test-key",
        smtp_user="u",
        smtp_password="p",
        email_from="a@b.com",
        email_to="c@d.com",
    )
    assert s.pipeline_ingest_subprocess is True
    assert s.pipeline_ingest_queue_size == 0
    assert s.ingestion_ledger_path == Path("./data/ingestion_ledger.db")
    assert s.chunk_target_tokens == 220
    assert s.chunk_max_tokens == 250
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_config.py::test_ingestion_optimization_defaults -v`
Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'pipeline_ingest_subprocess'`

- [ ] **Step 3: Add new fields to `Settings` in `src/digest_pipeline/config.py`, document in `.env.example`, and isolate `ingestion_ledger_path` in `tests/e2e/conftest.py`**

Add the 5 `Field(default=...)` definitions to `Settings` in `src/digest_pipeline/config.py`, add matching `PIPELINE_INGEST_SUBPROCESS`, `PIPELINE_INGEST_QUEUE_SIZE`, `INGESTION_LEDGER_PATH`, `CHUNK_TARGET_TOKENS`, `CHUNK_MAX_TOKENS` entries under `# ── Pipeline Performance` in `.env.example`, and set `ingestion_ledger_path=tmp_path / "ingestion_ledger.db"` in `e2e_settings` in `tests/e2e/conftest.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/config.py .env.example tests/unit/test_config.py tests/e2e/conftest.py
git commit -m "feat: add ingestion optimization settings and isolate e2e ledger path"
```

---

### Task 2: PDF Reader Resource Cleanup (`extractor.py`)

**Files:**
- Modify: `src/digest_pipeline/extractor.py:27-48`
- Modify: `tests/unit/test_extractor.py`

**Interfaces:**
- Consumes: `pypdf.PdfReader` context manager (`__enter__`/`__exit__`).
- Produces: unchanged `extract_text(pdf_path: Path, paper_id: str) -> ExtractionResult`, now closing `PdfReader` deterministically before returning.

- [ ] **Step 1: Write the failing tests in `tests/unit/test_extractor.py`**

Update existing tests so `mock_reader.__enter__.return_value = mock_reader`, and add tests asserting `__exit__` is called on both success and mid-page extraction error:

```python
@patch("digest_pipeline.extractor.PdfReader")
def test_extract_text_closes_reader_on_success(mock_reader_cls):
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Hello world"
    mock_reader = MagicMock()
    mock_reader.__enter__.return_value = mock_reader
    mock_reader.pages = [mock_page]
    mock_reader_cls.return_value = mock_reader

    result = extract_text(Path("/fake/path.pdf"), "1234.56789")

    assert result.parseable is True
    assert result.text == "Hello world"
    mock_reader.__enter__.assert_called_once()
    mock_reader.__exit__.assert_called_once()


@patch("digest_pipeline.extractor.PdfReader")
def test_extract_text_closes_reader_on_page_error(mock_reader_cls):
    mock_page = MagicMock()
    mock_page.extract_text.side_effect = RuntimeError("bad page")
    mock_reader = MagicMock()
    mock_reader.__enter__.return_value = mock_reader
    mock_reader.pages = [mock_page]
    mock_reader_cls.return_value = mock_reader

    result = extract_text(Path("/fake/path.pdf"), "1234.56789")

    assert result.parseable is False
    assert result.text == ""
    mock_reader.__exit__.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_extractor.py -v`
Expected: FAIL (`AssertionError: Expected '__enter__' to be called once. Called 0 times.`)

- [ ] **Step 3: Update `extract_text()` in `src/digest_pipeline/extractor.py`**

Wrap `PdfReader(pdf_path)` in `with PdfReader(pdf_path) as reader:`, extract page strings into a list, join and strip, clear the intermediate `pages_text` list before leaving the `try` block, and sanitize surrogates via `.encode("utf-8", errors="replace").decode("utf-8")`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_extractor.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/extractor.py tests/unit/test_extractor.py
git commit -m "fix: close PdfReader via context manager before chunking"
```

---

### Task 3: Independent SQLite Ingestion Ledger (`ingestion_ledger.py`)

**Files:**
- Create: `src/digest_pipeline/ingestion_ledger.py`
- Create: `tests/unit/test_ingestion_ledger.py`

**Interfaces:**
- Consumes: `digest_pipeline.fetcher.Paper`.
- Produces:
  - `LEGACY_CHUNKER_VERSION = "legacy"`
  - `@dataclass(frozen=True) class IngestionRecord(canonical_paper_id: str, storage_paper_id: str, source: str, content_fingerprint: str, chunker_version: str, embedder_version: str, chunk_count: int | None, status: str, ingested_at: str, updated_at: str)`
  - `canonicalize_paper_id(paper_id: str, source: str = "arxiv") -> str`
  - `compute_content_fingerprint(paper: Paper) -> str`
  - `is_record_current(record: IngestionRecord, *, fingerprint: str, chunker_version: str, embedder_version: str) -> bool`
  - `class IngestionLedger`:
    - `__init__(self, path: Path)` (creates parent dirs, opens SQLite with `WAL` + `synchronous=NORMAL`, ensures `ingested_papers` table)
    - `get(self, canonical_paper_id: str) -> IngestionRecord | None`
    - `get_many(self, canonical_paper_ids: list[str]) -> dict[str, IngestionRecord]`
    - `upsert(self, *, canonical_paper_id: str, storage_paper_id: str, source: str, content_fingerprint: str, chunker_version: str, embedder_version: str, chunk_count: int | None, status: str) -> IngestionRecord` (commits immediately, preserves original `ingested_at` on update)
    - `close(self) -> None` and `__enter__` / `__exit__`

- [ ] **Step 1: Write the failing tests in `tests/unit/test_ingestion_ledger.py`**

```python
from datetime import datetime, timezone
from pathlib import Path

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
    fp_missing = compute_content_fingerprint(_paper(pdf_path=tmp_path / "missing.pdf", abstract="abc"))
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

    assert is_record_current(stored, fingerprint="pdf:1", chunker_version="v2", embedder_version="e1")
    assert not is_record_current(stored, fingerprint="pdf:changed", chunker_version="v2", embedder_version="e1")
    assert not is_record_current(stored, fingerprint="pdf:1", chunker_version="v3", embedder_version="e1")
    assert is_record_current(legacy, fingerprint="pdf:2", chunker_version="v2", embedder_version="e1")
    assert not is_record_current(legacy, fingerprint="pdf:new", chunker_version="v2", embedder_version="e1")
    assert is_record_current(unparseable, fingerprint="pdf:3", chunker_version="v2", embedder_version="e1")
    assert not is_record_current(unparseable, fingerprint="pdf:new", chunker_version="v2", embedder_version="e1")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_ingestion_ledger.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'digest_pipeline.ingestion_ledger'`

- [ ] **Step 3: Implement `src/digest_pipeline/ingestion_ledger.py`**

Implement the schema, helpers, and `IngestionLedger` matching the Interfaces block above. Use `re.sub(r"v\d+$", "", ...)` for arXiv/HF version stripping, stream PDF hashing in 64 KiB chunks, enable `PRAGMA journal_mode=WAL` and `PRAGMA synchronous=NORMAL`, batch `get_many` in slices of 500 for SQLite bind-parameter safety, and commit immediately inside `upsert()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_ingestion_ledger.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/ingestion_ledger.py tests/unit/test_ingestion_ledger.py
git commit -m "feat: add SQLite ingestion ledger with canonical ID and fingerprint tracking"
```

---

### Task 4: Persistent MiniLM Embedder & Unpadded Token Counter (`embedder.py`)

**Files:**
- Create: `src/digest_pipeline/embedder.py`
- Create: `tests/unit/test_embedder.py`

**Interfaces:**
- Consumes: `chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2`, `tokenizers.Tokenizer`.
- Produces:
  - `EMBEDDER_VERSION = "onnx_mini_lm_l6_v2:256"`
  - `class PersistentMiniLMEmbedder`:
    - `__init__(self, preferred_providers: list[str] | None = None)` (instantiates one `ONNXMiniLM_L6_V2`)
    - `warmup(self) -> float` (calls `_download_model_if_not_exists()` + one `"warmup"` embed, returns elapsed seconds)
    - `embed(self, documents: list[str]) -> list[np.ndarray]` (returns `[]` for empty input; delegates directly to the single `ONNXMiniLM_L6_V2` instance)
  - `get_minilm_token_counter() -> Callable[[str], int]` (cached under `threading.Lock`, loads `ONNXMiniLM_L6_V2.DOWNLOAD_PATH / "onnx" / "tokenizer.json"` with `no_padding()` and `no_truncation()`, returns `lambda text: len(tok.encode(text, add_special_tokens=False).ids)`)

- [ ] **Step 1: Write the failing tests in `tests/unit/test_embedder.py`**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_embedder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'digest_pipeline.embedder'`

- [ ] **Step 3: Implement `src/digest_pipeline/embedder.py`**

Implement `EMBEDDER_VERSION`, `PersistentMiniLMEmbedder`, and thread-safe double-checked `get_minilm_token_counter()` (calling `ONNXMiniLM_L6_V2()._download_model_if_not_exists()` if `tokenizer.json` is not yet cached on disk).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_embedder.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/embedder.py tests/unit/test_embedder.py
git commit -m "feat: add persistent MiniLM ONNX embedder and unpadded token counter"
```

---

### Task 5: MiniLM-Aligned Chunk Normalization (`chunker.py`)

**Files:**
- Modify: `src/digest_pipeline/chunker.py`
- Modify: `tests/unit/test_chunker.py`

**Interfaces:**
- Consumes: `get_minilm_token_counter` from `digest_pipeline.embedder`.
- Produces:
  - `DEFAULT_TARGET_TOKENS = 220`
  - `DEFAULT_MAX_TOKENS = 250`
  - `chunker_version(target_tokens: int = DEFAULT_TARGET_TOKENS, max_tokens: int = DEFAULT_MAX_TOKENS) -> str`
  - `normalize_chunks(raw_texts: list[str], *, target_tokens: int = DEFAULT_TARGET_TOKENS, max_tokens: int = DEFAULT_MAX_TOKENS, token_counter: Callable[[str], int]) -> list[str]`
  - `chunk_text_with_stats(text: str, *, target_tokens: int = DEFAULT_TARGET_TOKENS, max_tokens: int = DEFAULT_MAX_TOKENS, token_counter: Callable[[str], int] | None = None, paper_id: str | None = None) -> tuple[list[TextChunk], int]`
  - `chunk_text(text: str, *, target_tokens: int = DEFAULT_TARGET_TOKENS, max_tokens: int = DEFAULT_MAX_TOKENS, token_counter: Callable[[str], int] | None = None, paper_id: str | None = None) -> list[TextChunk]`

- [ ] **Step 1: Write the failing tests in `tests/unit/test_chunker.py`**

Append tests (preserving the existing `test_get_chunker_concurrent_calls_create_single_instance` test):

```python
from digest_pipeline.chunker import (
    chunk_text_with_stats,
    chunker_version,
    normalize_chunks,
)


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
    result = normalize_chunks([long_span], target_tokens=20, max_tokens=25, token_counter=_word_count)
    assert len(result) > 1
    assert all(_word_count(c) <= 25 for c in result)
    assert "Sentence number 0" in result[0]
    assert "Sentence number 39" in result[-1]


def test_normalize_chunks_splits_unspaced_giant_token():
    # Simulate subword tokenizer where every 4 chars = 1 token
    char_counter = lambda s: (len(s) + 3) // 4 if s else 0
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_chunker.py -v`
Expected: FAIL with `ImportError: cannot import name 'chunk_text_with_stats'`

- [ ] **Step 3: Implement chunk normalization in `src/digest_pipeline/chunker.py`**

Implement:
- `_is_section_heading(text: str) -> bool` matching leading markdown `#` headings or numbered/standard academic section titles on the first line (case-insensitive).
- `_split_oversized(text: str, max_tokens: int, token_counter: Callable[[str], int]) -> list[str]` splitting recursively on `\n\n`, then `(?<=[.!?])\s+`, then `\n`, then whitespace words, then binary/proportional character slicing for single unspaced tokens exceeding `max_tokens` (always guaranteeing strict progress).
- `normalize_chunks(...)` stripping empties, splitting any piece with `token_counter(p) > max_tokens`, then merging adjacent pieces while `token_counter(buffer + "\n\n" + piece) <= target_tokens` and flushing before any piece where `_is_section_heading(piece)` is True.
- `chunk_text_with_stats(...)` returning `(chunks, raw_count)` and logging with `paper_id` when supplied (short-circuiting empty/whitespace `text` to `([], 0)`), and `chunk_text(...)` delegating to it.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_chunker.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/chunker.py tests/unit/test_chunker.py
git commit -m "feat: align chunk sizing to MiniLM 256-token window with section preservation"
```

---

### Task 6: Vector Store Explicit Embeddings, Existence Probe & Deletion (`vectorstore.py`)

**Files:**
- Modify: `src/digest_pipeline/vectorstore.py`
- Modify: `tests/unit/test_vectorstore.py`

**Interfaces:**
- Consumes: `chromadb.Collection`.
- Produces:
  - `store_chunks(paper: Paper, chunks: list[TextChunk], settings: Settings, *, collection: chromadb.Collection | None = None, embeddings: Sequence[Any] | None = None) -> list[StoredChunk]`
  - `store_unparseable(paper: Paper, settings: Settings, *, collection: chromadb.Collection | None = None, embeddings: Sequence[Any] | None = None) -> None`
  - `check_existing_papers(paper_ids: list[str], collection: chromadb.Collection, *, batch_size: int = 250) -> dict[str, str]` (returns `{paper_id: "stored" | "unparseable"}`, preferring `"stored"`)
  - `delete_ids(ids: list[str], collection: chromadb.Collection) -> None`

- [ ] **Step 1: Write the failing tests in `tests/unit/test_vectorstore.py`**

Append tests (preserving all existing tests):

```python
from digest_pipeline.vectorstore import check_existing_papers, delete_ids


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_vectorstore.py -v`
Expected: FAIL with `ImportError: cannot import name 'check_existing_papers'`

- [ ] **Step 3: Update `src/digest_pipeline/vectorstore.py`**

Add optional `embeddings` keyword parameter to `store_chunks()` and `store_unparseable()` (passing `embeddings=embeddings` into `collection.upsert(...)` only when `embeddings is not None` so existing callers/mocks stay compatible), and implement `check_existing_papers()` and `delete_ids()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_vectorstore.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/vectorstore.py tests/unit/test_vectorstore.py
git commit -m "feat: support explicit embeddings, existence probing, and chunk deletion in vectorstore"
```

---

### Task 7: Decoupled Producer/Consumer Ingestion Engine (`ingest.py`)

**Files:**
- Create: `src/digest_pipeline/ingest.py`
- Create: `tests/unit/test_ingest.py`

**Interfaces:**
- Consumes: `IngestionLedger`, `IngestionRecord`, `LEGACY_CHUNKER_VERSION`, `canonicalize_paper_id`, `compute_content_fingerprint`, `is_record_current` (`ingestion_ledger.py`); `EMBEDDER_VERSION`, `PersistentMiniLMEmbedder`, `get_minilm_token_counter` (`embedder.py`); `chunk_text_with_stats`, `chunker_version`, `_get_chunker` (`chunker.py`); `extract_text` (`extractor.py`); `_get_collection`, `store_chunks`, `store_unparseable`, `check_existing_papers`, `delete_ids`, `VectorStoreError` (`vectorstore.py`).
- Produces:
  - `@dataclass class IngestionStats(total: int, processed: int, newly_ingested: int, skipped_ledger: int, skipped_chroma: int, revisions: int, unparseable: int, failed: int, total_chunks: int, wall_s: float)`
  - `@dataclass class IngestionResult(processed_papers: list[Paper], stats: IngestionStats)`
  - `ingest_papers_in_process(papers: list[Paper], settings: Settings) -> IngestionResult`

- [ ] **Step 1: Write the failing tests in `tests/unit/test_ingest.py`**

```python
import logging
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from digest_pipeline.chunker import TextChunk
from digest_pipeline.extractor import ExtractionResult
from digest_pipeline.fetcher import Paper
from digest_pipeline.ingest import ingest_papers_in_process
from digest_pipeline.ingestion_ledger import IngestionLedger, LEGACY_CHUNKER_VERSION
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
    return make_settings(
        ingestion_ledger_path=tmp_path / "ledger.db",
        chroma_persist_dir=tmp_path / "chroma",
        pipeline_ingest_subprocess=False,
        pipeline_ingest_workers=2,
        **overrides,
    )


@patch("digest_pipeline.ingest._get_collection")
def test_all_ledger_hits_never_open_chroma_and_keep_digest_eligibility(
    mock_get_coll, make_settings, tmp_path
):
    settings = _settings(make_settings, tmp_path)
    p1 = _make_paper("2603.00001", abstract="A")
    p2 = _make_paper("2603.00002", abstract="B")

    from digest_pipeline.chunker import chunker_version
    from digest_pipeline.embedder import EMBEDDER_VERSION
    from digest_pipeline.ingestion_ledger import compute_content_fingerprint

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        ledger.upsert(
            canonical_paper_id="2603.00001",
            storage_paper_id="2603.00001",
            source="arxiv",
            content_fingerprint=compute_content_fingerprint(p1),
            chunker_version=chunker_version(settings.chunk_target_tokens, settings.chunk_max_tokens),
            embedder_version=EMBEDDER_VERSION,
            chunk_count=3,
            status="stored",
        )
        ledger.upsert(
            canonical_paper_id="2603.00002",
            storage_paper_id="2603.00002",
            source="arxiv",
            content_fingerprint=compute_content_fingerprint(p2),
            chunker_version=chunker_version(settings.chunk_target_tokens, settings.chunk_max_tokens),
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
    mock_get_coll, mock_emb_cls, mock_tok, mock_chunker, mock_chunk_stats, mock_store, mock_del,
    make_settings, tmp_path,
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
    mock_get_coll, mock_emb_cls, mock_tok, mock_chunker, mock_chunk_stats, mock_store, mock_del,
    make_settings, tmp_path,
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
    mock_get_coll, mock_emb_cls, mock_tok, mock_chunker, mock_chunk_stats, mock_store, mock_del,
    make_settings, tmp_path,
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
    mock_get_coll, mock_check, mock_emb_cls, mock_tok, mock_chunker, mock_chunk_stats, mock_store,
    make_settings, tmp_path,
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
    mock_get_coll, mock_check, mock_emb_cls, mock_tok, mock_chunker, mock_extract, mock_store_unp,
    make_settings, tmp_path,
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
    mock_get_coll, mock_check, mock_emb_cls, mock_tok, mock_chunker, mock_chunk_stats, mock_store,
    make_settings, tmp_path, caplog,
):
    settings = _settings(make_settings, tmp_path, pipeline_ingest_workers=2, pipeline_ingest_queue_size=1)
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'digest_pipeline.ingest'`

- [ ] **Step 3: Implement `ingest_papers_in_process()` and helpers in `src/digest_pipeline/ingest.py`**

Implement:
- Upfront ledger pre-check + intra-batch `canonical_paper_id` deduplication.
- Lazy Chroma open (skip Chroma completely if no revisions and no misses).
- Batched `check_existing_papers()` backfill on ledger misses.
- Bounded Stage A producer (`ThreadPoolExecutor` with `max_inflight = max(2, workers * 2)` futures using `concurrent.futures.wait(..., return_when=FIRST_COMPLETED)` so at most `max_inflight` futures exist at once; inline when `workers == 1`).
- Bounded `queue.Queue(maxsize=queue_size)` with timeout-checked `put(..., timeout=0.1)` observing `stop_event`.
- Dedicated Stage B consumer thread owning the single warmed `PersistentMiniLMEmbedder`, Chroma collection, and SQLite ledger writer; reconciles obsolete chunk IDs (exact count diff, changed `storage_paper_id`, legacy `chunk_count=None` 256-ID probing, `unparseable`↔`stored` transitions) strictly **after** `store_chunks`/`store_unparseable` succeeds; commits ledger immediately per paper; logs structured per-paper timing line keyed by `paper_id` and aggregate summary; drains queue on `stop_event`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/ingest.py tests/unit/test_ingest.py
git commit -m "feat: add decoupled bounded-queue ingestion engine with ledger and reconciliation"
```

---

### Task 8: Subprocess Isolation Worker & `pipeline.py` Integration

**Files:**
- Create: `src/digest_pipeline/ingest_worker.py` (zero top-level Chroma/ONNX/Chonkie imports: hosts `EXIT_CHROMA_ERROR`, `_serialize_paper`, `_deserialize_paper`, `ingest_papers_subprocess`, `ingest_papers`, and `main()` CLI entrypoint)
- Modify: `src/digest_pipeline/pipeline.py`
- Modify: `tests/unit/test_ingest.py`
- Modify: `tests/unit/test_pipeline.py`

**Interfaces:**
- Consumes: `ingest_papers_in_process` (`ingest.py`, imported lazily inside `main()` and in-process fallback so the parent never imports Chroma/ONNX/Chonkie in subprocess mode), `Settings.model_dump(mode="json")` / `Settings.model_validate()`.
- Produces:
  - `EXIT_CHROMA_ERROR = 2`
  - `_serialize_paper(paper: Paper) -> dict[str, Any]` / `_deserialize_paper(data: dict[str, Any]) -> Paper`
  - `ingest_papers_subprocess(papers: list[Paper], settings: Settings) -> list[Paper]`
  - `ingest_papers(papers: list[Paper], settings: Settings) -> list[Paper]` (dispatches to `ingest_papers_subprocess` or lazily imports `ingest_papers_in_process`)
  - `python -m digest_pipeline.ingest_worker --input <path> --output <path> [--verbose]`
  - `pipeline._ingest_papers(papers: list[Paper], settings: Settings) -> list[Paper]` (thin wrapper delegating to `ingest_worker.ingest_papers`, with zero top-level `chromadb`/ingestion imports in `pipeline.py`)

- [ ] **Step 1: Write the failing tests in `tests/unit/test_ingest.py` and `tests/unit/test_pipeline.py`**

Add to `tests/unit/test_ingest.py` (with `from pathlib import Path`):

```python
import json
import subprocess
from pathlib import Path
import pytest

from digest_pipeline.ingest_worker import (
    EXIT_CHROMA_ERROR,
    _deserialize_paper,
    _serialize_paper,
    ingest_papers,
    ingest_papers_subprocess,
)


def test_paper_json_roundtrip(tmp_path):
    pdf = tmp_path / "p.pdf"
    p = _make_paper("2603.00500", pdf_path=pdf)
    p.categories = ["cs.AI", "cs.LG"]
    p.upvotes = 42
    p.fields_of_study = ["Computer Science"]

    restored = _deserialize_paper(_serialize_paper(p))
    assert restored == p


@patch("digest_pipeline.ingest_worker.subprocess.run")
def test_ingest_papers_subprocess_maps_ids_back_to_original_papers(mock_run, make_settings, tmp_path):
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
```

And in `tests/unit/test_pipeline.py`: replace the old `_process_paper` / internal `_ingest_papers` unit tests with a test verifying `pipeline._ingest_papers` delegates to `ingest_worker.ingest_papers` and that `chromadb` is not imported as an attribute of `digest_pipeline.pipeline`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/unit/test_ingest.py tests/unit/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'digest_pipeline.ingest_worker'`

- [ ] **Step 3: Implement `src/digest_pipeline/ingest_worker.py` and update `src/digest_pipeline/pipeline.py`**

- In `src/digest_pipeline/ingest_worker.py`: keep top-level imports strictly lightweight (stdlib + `Settings` + `Paper` only — NO `chromadb`/`chonkie`/`embedder`/`ingest`). Implement `EXIT_CHROMA_ERROR = 2`, `_serialize_paper`, `_deserialize_paper`, `ingest_papers_subprocess` (using `tempfile.TemporaryDirectory`, `settings.model_dump(mode="json")`, `subprocess.run([sys.executable, "-m", "digest_pipeline.ingest_worker", ...], check=False)` inheriting stdout/stderr, passing `--verbose` when root logger is `<= logging.DEBUG`), `ingest_papers` (lazily imports `ingest_papers_in_process` only when `pipeline_ingest_subprocess=False`), and `main()` CLI entrypoint (lazily imports `ingest_papers_in_process` + `VectorStoreError`, writes `output.json`, exits `2` on startup `VectorStoreError`, `0` otherwise).
- In `src/digest_pipeline/pipeline.py`: remove top-level `import chromadb`, `_process_paper`, and direct `chunker`/`extractor`/`vectorstore` imports; have `_ingest_papers(papers, settings)` call `ingest_papers(papers, settings)` from `digest_pipeline.ingest_worker`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_ingest.py tests/unit/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/ingest_worker.py src/digest_pipeline/pipeline.py tests/unit/test_ingest.py tests/unit/test_pipeline.py
git commit -m "feat: isolate ingestion in short-lived child process and wire into pipeline"
```

---

### Task 9: Isolated Integration Tests & Full Regression Verification

**Files:**
- Create: `tests/integration/test_ingestion_optimization.py`

**Interfaces:**
- Consumes: `PersistentMiniLMEmbedder`, `DefaultEmbeddingFunction`, `ingest_papers` (`ingest_worker.py`), `ingest_papers_in_process` (`ingest.py`), `IngestionLedger`, `chromadb.PersistentClient`, `reportlab` (dev dependency).
- Produces: isolated `@pytest.mark.integration` suite proving vector agreement, zero re-embedding on overlapping runs, revision stale-chunk cleanup, and real subprocess durability in `tmp_path`.

- [ ] **Step 1: Write integration tests in `tests/integration/test_ingestion_optimization.py`**

Create helper `_make_pdf(path: Path, paragraphs: list[str])` using `reportlab`, and write 4 `@pytest.mark.integration` tests:
1. `test_persistent_embedder_matches_chroma_default_vectors`: embeds 3 representative chunks with both `PersistentMiniLMEmbedder` and `DefaultEmbeddingFunction()`, asserts exact shape `(384,)` and `np.allclose(..., atol=1e-6)`.
2. `test_overlapping_runs_skip_reembedding_while_preserving_digest_eligibility`: runs `ingest_papers_in_process` twice on 2 generated PDFs with isolated `tmp_path` ChromaDB + SQLite ledger; Run 1 has `newly_ingested == 2`; Run 2 has `skipped_ledger == 2`, `newly_ingested == 0`, and still returns both papers in `processed_papers`.
3. `test_revised_shorter_pdf_removes_obsolete_chroma_chunks`: Run 1 ingests a multi-page PDF producing `N > 1` chunks; Run 2 replaces the PDF with a 1-paragraph PDF producing `M < N` chunks; asserts Chroma contains IDs `0..M-1`, does NOT contain IDs `M..N-1`, and ledger `chunk_count == M`.
4. `test_subprocess_isolation_persists_chroma_and_ledger_durably`: runs `ingest_papers([paper], settings)` with `pipeline_ingest_subprocess=True` on an isolated `tmp_path`; asserts the original `Paper` instance is returned and opening a fresh `PersistentClient` + `IngestionLedger` afterwards finds all stored chunks and the committed ledger row.

- [ ] **Step 2: Run the new integration tests**

Run: `pytest tests/integration/test_ingestion_optimization.py -v`
Expected: PASS (4 passed)

- [ ] **Step 3: Run the full project verification suite & verify untouched email/report files**

Run:
```bash
pytest tests/unit -v
pytest tests/integration -m "not network" -v
pytest tests/e2e -v
ruff check src tests
git diff --name-only 0b080fa..HEAD
```
Expected:
- All unit, integration (non-network), and e2e tests PASS with 0 failures.
- `ruff check src tests` exits 0 with 0 errors.
- `git diff --name-only` confirms zero changes to `emailer.py`, `templates/`, `prompts/`, `ranker.py`, `summarizer.py`, and `postprocessor.py`.

- [ ] **Step 4: Commit integration tests**

```bash
git add tests/integration/test_ingestion_optimization.py
git commit -m "test: add isolated integration tests for ingestion optimizations"
```
