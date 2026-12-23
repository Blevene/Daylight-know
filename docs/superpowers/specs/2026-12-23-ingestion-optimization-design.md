# Ingestion Performance & Memory Optimization — Design Spec

**Date:** 2026-12-23  
**Source Review:** `docs/2026-12-21-ingestion-performance-review.md`

## 1. Problem & Goal

Daily ingestion currently takes ~5+ hours (208 papers / ~99,357 chunks) and holds ~31–32 GiB resident memory through the entire pipeline lifetime, including post-ingestion summarization and email generation. The root causes identified in the review are:

1. **Repeated ingestion of unselected papers:** Only papers selected for the final digest enter `data/seen_papers.json`; papers stored in ChromaDB but excluded by ranking (or interrupted mid-run) are re-extracted, re-chunked, re-embedded, and re-upserted if seen again.
2. **Per-call ONNX session recreation & CPU contention:** ChromaDB 1.5.1's `DefaultEmbeddingFunction.__call__` instantiates a fresh `ONNXMiniLM_L6_V2` on every `collection.upsert()`, while 4 concurrent workers compete across multiple ONNX thread pools and SQLite writes.
3. **Process-lifetime HNSW residency:** Opening the embedded `PersistentClient` loads the ~25 GiB level-zero HNSW index into the main process and holds it until the entire digest finishes.
4. **Misaligned chunk sizing:** Chonkie `SemanticChunker` (`chunk_size=2048`, `threshold=0.8`) produces both very short spans (mean 177 chars, which ONNX MiniLM still pads to 256 tokens) and oversized spans (>256 tokens, silently truncated by MiniLM).
5. **PDF resource retention & unkeyed timing logs:** `PdfReader` is not explicitly closed before chunking, all paper futures are submitted upfront, and chunk production logs omit `paper_id`.

**Goal:** Reduce daily ingestion wall time, slow future ChromaDB index growth, and release the ChromaDB HNSW memory footprint before ranking and summarization — purely as a backend ingestion optimization.

## 2. Global Constraints

- **Preserve final digest output and email formatting:** Do **not** modify `emailer.py`, `templates/`, `prompts/`, `ranker.py`, `summarizer.py`, `postprocessor.py`, `PaperAnalysis`, or `send_digest()`. Ranking selection, digest content, and email formatting remain identical.
- **Full ChromaDB collection compatibility:** Keep the existing `research_digest` collection, 384-dim `all-MiniLM-L6-v2` L2-normalized `float32` vector space, `{paper_id}_chunk_{i}` / `{paper_id}_unparseable` ID scheme, and existing chunk metadata keys untouched. No bulk re-indexing of historical vectors.
- **Forward-only ledger with Chroma backfill on miss:** New papers populate an independent ingestion ledger going forward; on a ledger miss, a single batched Chroma ID check avoids re-indexing papers already stored prior to deployment.
- **Preserve digest eligibility & full-pool archiving:** Papers already ingested (but not yet in `data/seen_papers.json`) must still be returned in `processed_papers` so they remain eligible for ranking/digest selection, and `archive_papers()` continues receiving the full fetched pool.
- **Enabled by default with config overrides:** All optimizations activate by default under `Settings`, with explicit environment variables to tune or disable subprocess isolation.
- **Python 3.10+ & existing dependencies only:** No new third-party runtime dependencies (uses stdlib `sqlite3`, `subprocess`, `queue`, `hashlib`, plus existing `chromadb`, `tokenizers`, `pypdf`, `chonkie`, `pydantic`).

## 3. Architecture & Module Layout

| Module | Action | Responsibility |
|---|---|---|
| `src/digest_pipeline/ingestion_ledger.py` | Create | Independent SQLite ingestion ledger (WAL mode, canonical IDs, content fingerprints, version tracking, atomic per-paper commits). |
| `src/digest_pipeline/embedder.py` | Create | Persistent warmed `ONNXMiniLM_L6_V2` embedder wrapper + thread-safe unpadded MiniLM WordPiece token counter. |
| `src/digest_pipeline/ingest.py` | Create | Bounded producer/consumer ingestion engine (`ingest_papers_in_process`), upfront ledger/backfill pre-check, obsolete-chunk reconciliation, per-stage timing logs, and parent-side subprocess launcher (`ingest_papers_subprocess`). |
| `src/digest_pipeline/ingest_worker.py` | Create | Thin CLI entrypoint (`python -m digest_pipeline.ingest_worker --input ... --output ...`) executed in the isolated child process. |
| `src/digest_pipeline/vectorstore.py` | Modify | Accept optional explicit `embeddings` in `store_chunks()` and `store_unparseable()`; add `check_existing_papers()` and `delete_ids()`. |
| `src/digest_pipeline/chunker.py` | Modify | Add deterministic MiniLM-token `normalize_chunks()` post-pass (split oversized spans, merge adjacent short spans respecting section boundaries), versioned chunker identifier, and `paper_id` logging. |
| `src/digest_pipeline/extractor.py` | Modify | Close `PdfReader` via context manager (`with PdfReader(pdf_path) as reader:`) and release intermediate page text before returning. |
| `src/digest_pipeline/pipeline.py` | Modify | Delegate `_ingest_papers()` to `ingest.ingest_papers()` and remove direct `chromadb`/ingestion imports from the parent process path. |
| `src/digest_pipeline/config.py` & `.env.example` | Modify | Add ingestion subprocess, queue size, ledger path, and chunk token budget settings. |

## 4. Component Design

### 4.1 Independent Ingestion Ledger (`ingestion_ledger.py`)

- Separate from `data/seen_papers.json` (which stays exclusively the 30-day digest email dedup ledger).
- Stored in SQLite at `settings.ingestion_ledger_path` (default `data/ingestion_ledger.db`) with `PRAGMA journal_mode=WAL` and `PRAGMA synchronous=NORMAL`.
- Table schema:

```sql
CREATE TABLE IF NOT EXISTS ingested_papers (
    canonical_paper_id  TEXT PRIMARY KEY,
    storage_paper_id    TEXT NOT NULL,
    source              TEXT NOT NULL,
    content_fingerprint TEXT NOT NULL,
    chunker_version     TEXT NOT NULL,
    embedder_version    TEXT NOT NULL,
    chunk_count         INTEGER,
    status              TEXT NOT NULL,
    ingested_at         TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);
```

- **Canonical paper ID (`canonicalize_paper_id(paper_id, source)`):**
  - For `arxiv` and `huggingface`: strip leading `hf_` (if present) and strip trailing version suffix `v\d+` (e.g. `hf_2603.12345v2` → `2603.12345`).
  - For `openalex` (and any other source): keep `paper_id` unchanged (e.g. `oa_W123456`).
- **Content fingerprint (`compute_content_fingerprint(paper)`):**
  - If `paper.pdf_path` is set and exists: `"pdf:" + sha256(file_bytes).hexdigest()` (streamed in 64 KiB blocks before opening `pypdf`).
  - Otherwise: `"abstract:" + sha256(paper.abstract.encode("utf-8")).hexdigest()`.
- **Satisfaction check (`is_current(record, fingerprint, chunker_version, embedder_version)`):**
  - `record.content_fingerprint == fingerprint` **and**
  - Either `record.status == "unparseable"`, or `record.chunker_version == "legacy"`, or (`record.chunker_version == chunker_version` and `record.embedder_version == embedder_version`).
  - Treating `chunker_version == "legacy"` as satisfied when the fingerprint matches prevents bulk re-indexing of pre-deployment Chroma papers while still re-indexing if a genuine paper revision changes the content fingerprint.
- **Durability:** Every `record_ingested(...)` call writes and commits immediately (`conn.commit()`), so a mid-run interruption preserves every completed paper.

### 4.2 Persistent MiniLM Embedder & Tokenizer (`embedder.py`)

- `EMBEDDER_VERSION = "onnx_mini_lm_l6_v2:256"`.
- `PersistentMiniLMEmbedder`:
  - Instantiates a single `chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2()` and reuses it across all `embed(documents)` calls for the entire run.
  - `warmup() -> float`: triggers `_download_model_if_not_exists()` and runs a single `"warmup"` forward pass, returning elapsed setup seconds for cold-start logging.
  - `embed(documents: list[str]) -> list[np.ndarray]`: returns `[]` for empty input; otherwise delegates directly to `self._ef(documents)`, guaranteeing bit-for-bit identical tokenization, mean pooling, L2 normalization, and 384-dim `float32` embeddings as Chroma's default embedder.
- **Unpadded token counter (`get_minilm_token_counter()`):**
  - `ONNXMiniLM_L6_V2.tokenizer` enables `padding(length=256)` and `truncation(max_length=256)`, which masks true chunk lengths.
  - `embedder.py` caches (under a `threading.Lock`) a dedicated `tokenizers.Tokenizer.from_file(...)` loaded from `ONNXMiniLM_L6_V2.DOWNLOAD_PATH / "onnx" / "tokenizer.json"` with `no_padding()` and `no_truncation()` called explicitly.
  - Exposes `count_tokens(text: str) -> int` using `len(tokenizer.encode(text, add_special_tokens=False).ids)`. Rust `tokenizers.Tokenizer` is thread-safe for concurrent Stage A workers.

### 4.3 Chunk Sizing Normalization (`chunker.py`)

- Keeps Chonkie `SemanticChunker` (`minishlab/potion-base-32M`, `threshold=0.8`, `chunk_size=2048`) to produce initial semantic spans.
- Adds `normalize_chunks(raw_texts: list[str], *, target_tokens: int, max_tokens: int, token_counter: Callable[[str], int]) -> list[str]`:
  1. Strip whitespace and drop empty spans.
  2. **Split oversized spans (`count > max_tokens`, default `250`):**
     - MiniLM's hard window is 256 tokens including `[CLS]` and `[SEP]`; `max_tokens=250` ensures zero silent truncation with safety headroom.
     - Recursively split any span exceeding `max_tokens` along decreasingly coarse boundaries: double newline (`\n\n`), sentence boundary (`(?<=[.!?])\s+`), single newline (`\n`), whitespace words, and finally character slices for pathological unspaced tokens. Every resulting piece satisfies `count <= max_tokens`.
  3. **Merge adjacent short spans (`<= target_tokens`, default `220`):**
     - Walk the split pieces in order, maintaining a current buffer.
     - **Section boundary preservation:** Before merging `piece` into `buffer`, check `_is_section_heading(piece)` (matches leading markdown headings `^#{1,6}\s+` or common academic section headings such as `^(?:\d+(?:\.\d+)*\.?\s+)?(?:Abstract|Introduction|Background|Related Work|Preliminaries|Methodology|Method|Methods|Approach|Experiments?|Evaluation|Results|Discussion|Limitations|Conclusion|Conclusions|Acknowledgments?|References|Appendix)\b` on the first line, case-insensitive). If `buffer` is non-empty and `piece` starts a new section, flush `buffer` first so the heading stays attached to its own section.
     - Otherwise, if `count(buffer + "\n\n" + piece) <= target_tokens`, merge into `buffer`; else flush `buffer` and start a new buffer with `piece`.
- `chunker_version(target_tokens: int, max_tokens: int) -> str` returns `f"chonkie_minilm_v2:t{target_tokens}:m{max_tokens}"`.
- `chunk_text_with_stats(text, *, target_tokens=220, max_tokens=250, token_counter=None, paper_id=None) -> tuple[list[TextChunk], int]` returns `(normalized_chunks, raw_chunk_count)`.
- `chunk_text(text, *, target_tokens=220, max_tokens=250, token_counter=None, paper_id=None) -> list[TextChunk]` delegates to `chunk_text_with_stats()` and returns only the normalized chunks, staying backward-compatible for callers passing only `text` and defaulting `token_counter` to `get_minilm_token_counter()`.

### 4.4 PDF Resource Cleanup (`extractor.py`)

- `extract_text(pdf_path: Path, paper_id: str) -> ExtractionResult` opens `PdfReader` inside a `with PdfReader(pdf_path) as reader:` block so underlying file streams and internal `pypdf` page/object caches are closed deterministically before returning (on both normal exit and exceptions).
- Joins extracted page text, clears the intermediate list, and strips UTF-8 surrogates once before returning.

### 4.5 Vector Store Extensions (`vectorstore.py`)

- `store_chunks(paper, chunks, settings, *, collection=None, embeddings=None)`:
  - Passes `embeddings=embeddings` to `collection.upsert(...)` when provided; preserves existing behavior when `embeddings is None`.
- `store_unparseable(paper, settings, *, collection=None, embeddings=None)`:
  - Passes `embeddings=embeddings` to `collection.upsert(...)` when provided.
- `check_existing_papers(paper_ids: list[str], collection: chromadb.Collection) -> dict[str, str]`:
  - Probes `{pid}_chunk_0` and `{pid}_unparseable` in a single `collection.get(ids=probe_ids, include=[])` call (batched at e.g. 500 IDs per call if very large).
  - Returns `{pid: "stored" | "unparseable"}` for papers already present in Chroma (preferring `"stored"` if both somehow exist).
- `delete_ids(ids: list[str], collection: chromadb.Collection) -> None`:
  - No-ops on empty `ids`; otherwise calls `collection.delete(ids=ids)`.

### 4.6 Decoupled Ingestion Engine (`ingest.py`)

`ingest_papers_in_process(papers: list[Paper], settings: Settings) -> IngestionResult`:

1. **Upfront Ledger Pre-check:**
   - Open `IngestionLedger(settings.ingestion_ledger_path)`.
   - Compute `canonical_id` and `content_fingerprint` for every paper.
   - Partition papers into:
     - `already_stored` (ledger hit, current, `status='stored'`) → added directly to `processed`, skipped from ingestion.
     - `already_unparseable` (ledger hit, current, `status='unparseable'`) → skipped from ingestion and excluded from `processed`.
     - `revisions` (ledger hit, fingerprint or non-legacy version changed) → queued with `prior_record`.
     - `ledger_misses` (not in ledger) → held for batched Chroma probe.
2. **Lazy Chroma Open & Batched Backfill:**
   - If `revisions` and `ledger_misses` are both empty, close the ledger and return immediately **without opening ChromaDB, Chonkie, or ONNX**.
   - Otherwise open `_get_collection(settings)` once (raising `VectorStoreError` on failure).
   - If `ledger_misses` is non-empty, run `check_existing_papers([p.paper_id for p in ledger_misses], collection)`:
     - Hits with `"stored"` → backfill ledger row (`chunker_version="legacy"`, `embedder_version=EMBEDDER_VERSION`, `chunk_count=None`, `status="stored"`), add to `processed`, skip ingestion.
     - Hits with `"unparseable"` → backfill ledger row (`chunker_version="legacy"`, `status="unparseable"`), skip ingestion.
     - Remaining misses join `revisions` as `work_items`.
   - Log upfront summary: `Ingestion pre-check: total=%d ledger_hits=%d chroma_backfills=%d revisions=%d to_ingest=%d`.
   - If `work_items` is empty, return immediately without warming Chonkie or ONNX.
3. **Warm Models:**
   - Warm Chonkie chunker (`_get_chunker()`) and MiniLM token counter before starting Stage A.
   - Instantiate and warm a single `PersistentMiniLMEmbedder` (`setup_s = embedder.warmup()`) and log `Warmed ONNXMiniLM_L6_V2 session in %.3fs`.
4. **Stage A (Bounded Producer Pool) → Bounded Queue → Stage B (Single Consumer):**
   - `workers = max(1, settings.pipeline_ingest_workers)`
   - `queue_size = settings.pipeline_ingest_queue_size or max(2, workers * 2)`
   - `max_inflight = max(2, workers * 2)`
   - Bounded `queue.Queue(maxsize=queue_size)` carries `_PreparedItem(paper, canonical_id, fingerprint, prior_record, chunks, raw_chunk_count, parseable, extract_s, chunk_s)`.
   - **Stage A:**
     - Submits at most `max_inflight` futures at a time to `ThreadPoolExecutor(max_workers=workers)` (or runs inline when `workers == 1`), submitting the next work item only as an in-flight future completes.
     - Each task extracts PDF text (or reads `paper.abstract`), runs `chunk_text_with_stats(..., target_tokens=settings.chunk_target_tokens, max_tokens=settings.chunk_max_tokens, paper_id=paper.paper_id)`, drops the raw `text` string immediately, and puts `_PreparedItem` onto the queue (respecting a `stop_event` so producers stop promptly on systemic failure).
     - After all Stage A work completes (or `stop_event` fires), pushes a `_SENTINEL` onto the queue.
   - **Stage B (dedicated thread):**
     - Pulls `_PreparedItem` items sequentially from the queue until `_SENTINEL`.
     - For `parseable=True` with non-empty chunks:
       1. Embed all chunks with the single `PersistentMiniLMEmbedder` (`embed_s`).
       2. Upsert to Chroma via `store_chunks(..., collection=collection, embeddings=embeddings)` (`upsert_s`).
       3. If `prior_record` exists, reconcile obsolete Chroma IDs **after** upsert succeeds:
          - If `prior_record.status == "unparseable"`: delete `[f"{prior_record.storage_paper_id}_unparseable"]`.
          - Else if `prior_record.storage_paper_id != paper.paper_id`: delete all prior chunk IDs (exact `0..prior_chunk_count-1` if known, else probe contiguous batches of 256 starting at 0 via `collection.get(ids=..., include=[])`).
          - Else if `prior_record.chunk_count is not None and len(chunks) < prior_record.chunk_count`: delete `[f"{paper.paper_id}_chunk_{i}" for i in range(len(chunks), prior_record.chunk_count)]`.
          - Else if `prior_record.chunk_count is None` (legacy backfill revision): probe trailing batches of 256 starting at `len(chunks)` until empty and delete found IDs.
       4. Commit ledger row (`status="stored"`, `chunk_count=len(chunks)`).
       5. Append `paper` to `processed`, reset `consecutive_failures = 0`.
     - For `parseable=False` (PDF unparseable):
       1. Embed `["[unparseable]"]` with `embedder`, call `store_unparseable(..., collection=collection, embeddings=...)`.
       2. If `prior_record` had chunks, delete obsolete chunk IDs after replacement succeeds.
       3. Commit ledger row (`status="unparseable"`, `chunk_count=0`).
       4. An unparseable PDF is an expected document condition rather than a systemic store failure, so it does not increment `consecutive_failures` (preventing false halts on consecutive scanned PDFs). Only embed/upsert/Chroma errors count toward the 5-consecutive-failure systemic halt.
     - For no-PDF/no-abstract skipped papers: log warning and continue (do not count as systemic failure).
     - On `VectorStoreError` or unexpected embed/upsert error: log exception, increment `consecutive_failures`; at `>= 5`, log critical systemic failure, set `stop_event` (causing Stage A to stop submitting and cancel pending futures), drain queue, and stop.
     - Log per-paper structured timing line:
       `Paper %s: status=%s raw_chunks=%d chunks=%d extract_s=%.3f chunk_s=%.3f embed_s=%.3f upsert_s=%.3f total_s=%.3f`
5. **Summary Log:**
   - `Ingestion complete: processed=%d newly_ingested=%d skipped_ledger=%d skipped_chroma=%d unparseable=%d failed=%d total_chunks=%d wall_s=%.2f`

### 4.7 Subprocess Isolation (`ingest.py` + `ingest_worker.py`)

- `ingest_papers(papers: list[Paper], settings: Settings) -> list[Paper]` (called by `pipeline._ingest_papers()`):
  - If `not papers`: return `[]`.
  - If `not settings.pipeline_ingest_subprocess`: call `ingest_papers_in_process(papers, settings)` directly (on `VectorStoreError` at startup, log critical and `sys.exit(1)`).
  - If `settings.pipeline_ingest_subprocess` (default `True`):
    - Create a `tempfile.TemporaryDirectory(prefix="digest_ingest_")`.
    - Serialize `{"settings": settings.model_dump(mode="json"), "papers": [_serialize_paper(p) for p in papers]}` to `input.json`.
    - Run `subprocess.run([sys.executable, "-m", "digest_pipeline.ingest_worker", "--input", str(in_path), "--output", str(out_path), *(["--verbose"] if verbose else [])], check=False)`.
    - Inherit stdout/stderr so all worker logs stream in real time into the parent's output/log file.
    - Exit code handling:
      - `0`: read `output.json` (`{"processed_paper_ids": [...], "stats": {...}}`) and map `processed_paper_ids` back to the original `Paper` instances (preserving exact `pdf_path` for `archive_papers()` and `_cleanup_pdf_dirs()`).
      - `2`: ChromaDB startup `VectorStoreError` → log critical and `sys.exit(1)`.
      - Any other non-zero code: log critical with exit code and `sys.exit(1)`.
- Because the parent process never opens `chromadb.PersistentClient` or imports ONNX/Chonkie during subprocess-isolated runs, all ~31 GiB of Chroma HNSW memory is reclaimed by the OS the instant `ingest_worker` exits — before ranking, summarization, post-processing, and email delivery begin.

### 4.8 Configuration (`config.py` & `.env.example`)

New fields on `Settings`:

```python
# ── Pipeline performance ─────────────────────────────────
pipeline_ingest_workers: int = Field(default=4)
pipeline_ingest_subprocess: bool = Field(default=True)
pipeline_ingest_queue_size: int = Field(default=0)
pipeline_postprocess_parallel: bool = Field(default=True)

# ── Ingestion ledger & chunking ──────────────────────────
ingestion_ledger_path: Path = Field(default=Path("./data/ingestion_ledger.db"))
chunk_target_tokens: int = Field(default=220)
chunk_max_tokens: int = Field(default=250)
```

Matching commented/default entries are added to `.env.example`.

## 5. Error Handling & Edge Cases

- **ChromaDB unreachable on startup:** Worker exits with code `2`; parent logs critical and exits `1` (matching existing EARS 2.4-3 behavior).
- **Mid-run crash / SIGTERM:** Every paper commits to SQLite immediately after its Chroma upsert succeeds; rerunning skips all already-completed papers without re-embedding.
- **Partial revision failure:** If `store_chunks()` raises `VectorStoreError` during a revision, obsolete chunk IDs are **not** deleted and the ledger row is **not** updated, leaving the previous index state intact.
- **Corrupted or empty PDF:** `PdfReader` context manager closes the handle even when `pypdf` raises; paper is flagged unparseable in Chroma and recorded in the ledger so it is not repeatedly retried unless its content fingerprint changes.
- **Duplicate `paper_id` within a single batch:** Deduplicate work items by `canonical_paper_id` in pre-check while preserving order.
- **Existing tests passing mocked `pipeline` internals:** Keep `_ingest_papers(papers, settings)` as the function in `pipeline.py` so existing pipeline tests patch cleanly and remain minimal to update.

## 6. Testing & Verification Strategy

- **Unit tests (`tests/unit/`):**
  - `test_ingestion_ledger.py`: table creation, WAL persistence across reopen, canonical ID normalization (`hf_`, arXiv `v\d+`, `oa_`), fingerprint computation (PDF vs abstract), `is_current()` for matching/revised/legacy rows, atomic per-paper commit.
  - `test_embedder.py`: single `ONNXMiniLM_L6_V2` instance reuse across calls (mocked constructor count == 1), warmup timing, empty list handling.
  - `test_chunker.py`: merging adjacent short spans up to `target_tokens`, preserving section boundaries (heading starts new chunk), splitting oversized spans `> max_tokens` (paragraphs, sentences, long unspaced words), empty spans dropped, thread-safe singleton test preserved.
  - `test_extractor.py`: verifies `PdfReader.__enter__` and `__exit__` are called on both success and extraction exception.
  - `test_vectorstore.py`: explicit `embeddings` passed through to `collection.upsert()` for both `store_chunks` and `store_unparseable`, `check_existing_papers()` stored/unparseable/missing mapping, `delete_ids()`.
  - `test_ingest.py`: Stage A/B producer-consumer flow, bounded in-flight futures cap, ledger hit skips extraction while keeping paper in `processed`, Chroma backfill on ledger miss, lazy Chroma skip when all papers hit ledger, revision obsolete-chunk reconciliation (fewer chunks, changed `storage_paper_id`, legacy `chunk_count=None` probing, unparseable↔stored transitions), 5-consecutive-failure fail-fast, subprocess launcher JSON round-trip and exit codes (`0`, `2`, `1`).
  - Update `test_pipeline.py` and `test_config.py` for new settings and `_ingest_papers` delegation.
- **Integration tests (`tests/integration/test_ingestion_optimization.py`):**
  - Uses isolated `tmp_path` ChromaDB + SQLite ledger + generated PDFs (via `reportlab` already in dev deps) + real `ONNXMiniLM_L6_V2` + real `ingest_worker` subprocess (never touches production `data/`):
    1. Exact vector agreement (`np.allclose`) between `PersistentMiniLMEmbedder` and Chroma's `DefaultEmbeddingFunction`.
    2. Two overlapping runs: Run 1 indexes all papers; Run 2 skips re-embedding (0 Chroma writes) while still returning all papers for digest eligibility.
    3. Revised paper with shorter PDF: upserts new chunks, removes trailing obsolete chunk IDs from Chroma, updates ledger `chunk_count`.
    4. End-to-end subprocess execution (`pipeline_ingest_subprocess=True`) returning processed papers and populating Chroma + SQLite durably after child exit.
- **Regression suite:** Full `pytest tests/unit` + `pytest tests/integration` + `ruff check src tests` must pass with zero warnings/errors, and all existing email/postprocessing/ranking tests must pass untouched.

## 7. Out of Scope

- Changes to email templates, digest formatting, LLM summarization, ranking, ELI5, implications, or critiques.
- Partitioning the existing 14.9M-vector ChromaDB index or migrating to an external Chroma server (follow-up if peak ingestion RSS needs further reduction beyond post-ingestion release).
- Changing `fetcher.py` download concurrency or skipping PDF downloads before fetch (preserves `archive_papers()` full-pool behavior).
