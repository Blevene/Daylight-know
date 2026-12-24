# Monthly ChromaDB Partitioning — Design Spec

**Date:** 2026-12-24  
**Context:** Follow-up to `docs/2026-12-23-ingestion-optimization-design.md` after validating the Dec 24 live run (`1h 59m` total; `upsert_s` into the 14.9M-vector index accounted for `5,154s` / ~86 min, or ~81% of ingestion wall time, and ~31 GiB peak worker RSS).

## 1. Problem & Goal

After PR #7 cut daily runtime from `5h 32m` to `1h 59m` and reduced daily vector growth by 72.8% (from ~92k raw chunks to 25,087 normalized chunks/day), two costs remain:

1. **Peak ingestion RAM (~31 GiB):** Opening the monolithic 14.9M-vector `research_digest` collection loads its ~25.3 GiB level-zero HNSW graph into RAM (~3m 10s just to load) to append ~25k chunks.
2. **HNSW insertion latency (~86 min/day):** Inserting into a 14.9M-node HNSW graph spends ~8.6s median per paper (`5,154s` total) vs. only `974s` (~16 min) for ONNX MiniLM embedding.

Because nothing currently queries `data/chromadb` directly, we can freeze the existing 14.9M-vector store untouched as a read-only `legacy` archive and route new daily writes into bounded **monthly ChromaDB partitions** (`YYYY-MM`, ~500k vectors / ~1 GiB max RAM each), while providing a federated search helper for future RAG/search queries.

**Goal:** Drop peak ingestion RAM from ~31 GiB to ~1–2 GiB and cut daily end-to-end runtime from `1h 59m` to ~25–35 minutes without migrating the 37 GiB legacy database or altering the emailed digest report.

## 2. Global Constraints

- **Preserve final digest output and email formatting:** Zero edits to `emailer.py`, `templates/`, `prompts/`, `ranker.py`, `summarizer.py`, `postprocessor.py`, `PaperAnalysis`, or `send_digest()`.
- **No bulk migration of legacy ChromaDB:** Keep existing `data/chromadb` (symlink → `/tank/Daylight-know-data/chromadb`) untouched and frozen as read-only `legacy`. Daily ingestion never opens `legacy` when partitioning is enabled.
- **Keep large data off the root disk:** Auto-resolve the partitions directory through `settings.chroma_persist_dir.resolve().parent / "chromadb_partitions"` so `./data/chromadb` lands on `/tank/Daylight-know-data/chromadb_partitions/YYYY-MM/` (off the 81%-full `/dev/sda1` disk) while test `tmp_path / "chromadb"` automatically isolates inside `tmp_path / "chromadb_partitions/YYYY-MM/"`.
- **In-place SQLite ledger migration:** Existing `data/ingestion_ledger.db` (201 rows from Dec 24) auto-migrates cleanly without data loss, tagging pre-existing rows `partition="legacy"`.
- **Enabled by default with opt-out:** `chroma_partitioning_enabled: bool = True`; setting `False` falls back to monolithic `chroma_persist_dir`.
- **No new third-party dependencies:** Uses only existing stdlib + `chromadb`, `pydantic-settings`, and `PersistentMiniLMEmbedder`.

## 3. Architecture & Module Layout

| Module | Action | Responsibility |
|---|---|---|
| `src/digest_pipeline/partitions.py` | Create | Partition naming (`YYYY-MM`, `legacy`), safe path validation, `list_partitions()`, and federated `search_partitions()` with cross-partition revision deduplication. |
| `src/digest_pipeline/config.py` & `.env.example` | Modify | Add `chroma_partitioning_enabled`, `chroma_partitions_dir`, and `resolved_chroma_partitions_dir` property. |
| `src/digest_pipeline/ingestion_ledger.py` | Modify | Add `partition` column (with automatic `ALTER TABLE` migration for existing SQLite ledgers), `IngestionRecord.partition`, and `upsert(..., partition=...)`. |
| `src/digest_pipeline/vectorstore.py` | Modify | Add optional `persist_dir: Path | None = None` parameter to `_get_collection()`. |
| `src/digest_pipeline/ingest.py` | Modify | Route active writes/backfills to the active monthly partition (or `legacy` when disabled), reconcile cross-month revisions cleanly without opening `legacy`, and log `partition=%s`. |

## 4. Component Design

### 4.1 Configuration (`config.py` & `.env.example`)

New fields on `Settings`:

```python
# ── ChromaDB ────────────────────────────────────────────────
chroma_persist_dir: Path = Field(default=Path("./data/chromadb"))
chroma_collection: str = Field(default="research_digest")
chroma_partitioning_enabled: bool = Field(default=True)
chroma_partitions_dir: Path | None = Field(default=None)

@property
def resolved_chroma_partitions_dir(self) -> Path:
    """Base directory holding monthly ChromaDB partitions."""
    if self.chroma_partitions_dir is not None:
        return self.chroma_partitions_dir
    return self.chroma_persist_dir.resolve().parent / "chromadb_partitions"
```

- When `chroma_persist_dir` is `./data/chromadb` (a symlink to `/tank/Daylight-know-data/chromadb`), `resolved_chroma_partitions_dir` returns `/tank/Daylight-know-data/chromadb_partitions`.
- When `chroma_persist_dir` is `tmp_path / "chromadb"` in tests, `resolved_chroma_partitions_dir` returns `tmp_path / "chromadb_partitions"`.
- When `chroma_persist_dir` is an unwritable path like `/proc/nonexistent/impossible`, `resolved_chroma_partitions_dir` resolves to `/proc/nonexistent/chromadb_partitions` (still unwritable, preserving E2E `VectorStoreError` exit-code-1 behavior).
- `.env.example` documents `CHROMA_PARTITIONING_ENABLED="true"` and commented `# CHROMA_PARTITIONS_DIR=""`.

### 4.2 Partition Helpers & Federated Search (`partitions.py`)

Constants & helpers:
- `LEGACY_PARTITION = "legacy"`
- `_MONTHLY_PARTITION_RE = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")`
- `active_partition_name(now: datetime | None = None) -> str`: returns `(now or datetime.now(timezone.utc)).strftime("%Y-%m")`.
- `partition_path(partition: str, settings: Settings) -> Path`:
  - If `partition == LEGACY_PARTITION`: returns `settings.chroma_persist_dir`.
  - If `_MONTHLY_PARTITION_RE.match(partition)`: returns `settings.resolved_chroma_partitions_dir / partition`.
  - Otherwise: raises `ValueError(f"Invalid partition name: {partition!r}")` (blocks path traversal).
- `list_partitions(settings: Settings, *, include_legacy: bool = False) -> list[str]`:
  - Scans `settings.resolved_chroma_partitions_dir` (if it exists) for subdirectories matching `_MONTHLY_PARTITION_RE`, sorted newest-first (`reverse=True`).
  - If `include_legacy` is `True` and `settings.chroma_persist_dir.exists()`: appends `LEGACY_PARTITION` at the end.

Federated search:
- `@dataclass(frozen=True) class SearchHit(doc_id: str, partition: str, distance: float, document: str, metadata: dict[str, Any])`
- `search_partitions(query: str, settings: Settings, *, n_results: int = 10, partitions: list[str] | None = None, include_legacy: bool = False, where: dict[str, Any] | None = None, embedder: PersistentMiniLMEmbedder | None = None) -> list[SearchHit]`:
  1. If `not query.strip()` or `n_results <= 0`: return `[]`.
  2. Resolve target partitions: explicit `partitions` if provided (each validated by `partition_path`), else `list_partitions(settings, include_legacy=include_legacy)`. If empty, return `[]`.
  3. Embed `[query]` **once** using `embedder` (or a new `PersistentMiniLMEmbedder()`), producing a 384-dim `float32` query vector identical to Chroma's default MiniLM space.
  4. Query each existing partition in order via `_get_collection(settings, persist_dir=path)`:
     - Skip empty collections (`collection.count() == 0`) or missing directories.
     - Query with `query_embeddings=query_embeddings`, `n_results=min(n_results, count)`, `where=where`, `include=["documents", "metadatas", "distances"]`.
     - Collect candidate `SearchHit` objects.
  5. **Cross-partition revision deduplication:**
     - Derive each hit's canonical paper ID by stripping `_chunk_\d+` or `_unparseable` from `doc_id` and calling `canonicalize_paper_id(raw_id, metadata.get("source", "arxiv"))`.
     - If `settings.ingestion_ledger_path.exists()`, batch-lookup all candidate canonical paper IDs in `IngestionLedger`: if the ledger records an authoritative `partition` for a paper and a hit came from a *different* partition (e.g. a stale `"legacy"` chunk after the paper was revised into `"2026-12"`), drop the stale hit.
     - Additionally (if no ledger exists), prefer hits from the earliest-listed (newest) partition whenever the same `doc_id` appears in multiple partitions.
  6. Sort remaining hits by `(hit.distance, partition_rank[hit.partition], hit.doc_id)` ascending and return `hits[:n_results]`.

### 4.3 Partition-Aware SQLite Ingestion Ledger (`ingestion_ledger.py`)

- Update schema to include `partition TEXT NOT NULL DEFAULT 'legacy'`:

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
    updated_at          TEXT NOT NULL,
    partition           TEXT NOT NULL DEFAULT 'legacy'
);
```

- **Auto-migration in `IngestionLedger.__init__`:** After `CREATE TABLE IF NOT EXISTS`, check `PRAGMA table_info(ingested_papers)`. If `"partition"` is absent, run `ALTER TABLE ingested_papers ADD COLUMN partition TEXT NOT NULL DEFAULT 'legacy'` and commit immediately.
- Add `partition: str = LEGACY_PARTITION` field to `IngestionRecord` and `partition: str = LEGACY_PARTITION` keyword argument to `IngestionLedger.upsert(...)` (persisted on both insert and `ON CONFLICT DO UPDATE`).
- `is_record_current(...)` remains partition-agnostic: a paper already stored in `"legacy"` or any prior month with a matching fingerprint and versions is current and skipped from re-ingestion (while staying in `processed_papers` for digest eligibility).

### 4.4 Vector Store & Partitioned Ingestion (`vectorstore.py`, `ingest.py`)

- **`vectorstore._get_collection(settings: Settings, *, persist_dir: Path | None = None) -> chromadb.Collection`:**
  - Uses `target_dir = persist_dir if persist_dir is not None else settings.chroma_persist_dir`.
  - Creates `target_dir` (`target_dir.mkdir(parents=True, exist_ok=True)`) before opening `chromadb.PersistentClient(path=str(target_dir))`, wrapping any `OSError`/Chroma exception in `VectorStoreError`.
- **`ingest.ingest_papers_in_process(papers: list[Paper], settings: Settings)`:**
  - Resolves target partition once at start:
    - If `settings.chroma_partitioning_enabled`: `active_partition = active_partition_name()`, `active_dir = partition_path(active_partition, settings)`.
    - Else: `active_partition = LEGACY_PARTITION`, `active_dir = settings.chroma_persist_dir`.
  - Lazy open: still skips opening ChromaDB entirely if all papers hit the SQLite ledger.
  - Opens active collection via `_get_collection(settings, persist_dir=active_dir)` when revisions or ledger misses exist. Never opens `legacy` when `chroma_partitioning_enabled=True`.
  - Batched existence backfill (`check_existing_papers`) probes only the active partition and records `partition=active_partition`.
  - **Cross-partition revision reconciliation (strictly after replacement upsert succeeds):**
    - `prior is None`: no-op.
    - `prior.partition == active_partition`: reconcile obsolete IDs directly in the active collection (unchanged).
    - `prior.partition == LEGACY_PARTITION` and `active_partition != LEGACY_PARTITION`: **do not open `legacy`**; log debug note and commit the updated ledger row with `partition=active_partition`.
    - `prior.partition` is a different monthly partition (e.g. `"2026-12"` revised in `"2027-01"`):
      - Resolve `prior_dir = partition_path(prior.partition, settings)`. If `prior_dir.exists()`, open (cached per run in `prior_collections: dict[str, chromadb.Collection]`) and delete all prior IDs (`0..prior.chunk_count-1`, or probed if `chunk_count is None`, or `_unparseable` if `prior.status == "unparseable"`).
      - Wrap prior-partition cleanup in `try/except Exception` with warning log so a transient failure on an older partition never blocks committing the new `active_partition` ledger row.
  - Every `ledger.upsert(...)` records `partition=active_partition`.
  - Logs include `partition=%s` in `Ingestion pre-check` and `Ingestion complete`.

## 5. Error Handling & Edge Cases

- **Month rollover mid-run (e.g. job starts 23:59 UTC on Dec 31):** `active_partition` is resolved once at the start of `ingest_papers_in_process()` so all papers in a run target one consistent partition.
- **Invalid/corrupt partition name stored in ledger or passed to `search_partitions`:** `partition_path()` validates against `LEGACY_PARTITION` or `^\d{4}-(?:0[1-9]|1[0-2])$` and raises `ValueError` (never allowing `..` traversal).
- **Unwritable partition directory (e.g. `/proc/nonexistent/...`):** `_get_collection()` raises `VectorStoreError`, worker exits `2`, parent halts with exit code `1`.
- **Empty or missing partition during `search_partitions`:** Skipped cleanly without raising (`collection.count() == 0` guard prevents Chroma's `n_results > count` warning/error).
- **Existing tests expecting `settings.chroma_persist_dir`:** Update `tests/integration/test_ingestion_optimization.py` tests that directly inspect `PersistentClient(path=str(settings.chroma_persist_dir))` to pass `chroma_partitioning_enabled=False` (preserving monolithic path coverage) while `tests/integration/test_partitions_integration.py` tests the default partitioned path end-to-end.

## 6. Testing & Verification Strategy

- **Unit tests (`tests/unit/`):**
  - `test_partitions.py`: `active_partition_name()`, `partition_path()` validation & traversal rejection, `list_partitions()` newest-first ordering + optional `legacy`, `search_partitions()` single-embed fan-out, distance sorting, empty-partition skip, and ledger-based stale `legacy` revision filtering.
  - `test_config.py`: `chroma_partitioning_enabled` default `True`, `resolved_chroma_partitions_dir` auto-resolution (including symlink resolution!) and explicit override.
  - `test_ingestion_ledger.py`: `partition` field roundtrip AND automatic `ALTER TABLE` migration on a pre-existing DB created without the `partition` column.
  - `test_vectorstore.py`: `_get_collection(..., persist_dir=...)` creates/opens target dir and wraps errors in `VectorStoreError`.
  - `test_ingest.py`: partitioned write routing (`persist_dir` matches active month), monolithic fallback (`chroma_partitioning_enabled=False`), cross-month revision deletes stale IDs from prior monthly partition, and `"legacy"` revision writes to active month without opening `"legacy"`.
- **Integration tests (`tests/integration/test_partitions_integration.py`):**
  - Isolated `tmp_path` real ChromaDB + SQLite ledger + `ONNXMiniLM_L6_V2` + `ingest_worker` subprocess:
    1. Multi-month ingestion (`2026-11` and `2026-12`) + `search_partitions()` cross-partition ranking.
    2. Cross-month revision (`2026-11` → `2026-12`): verifies new chunks in `2026-12`, old chunks deleted from `2026-11`, ledger updated, search returns only revised chunks.
    3. Legacy revision (`legacy` → `2026-12`): verifies `legacy` dir is untouched, new chunks in `2026-12`, and `search_partitions(..., include_legacy=True)` drops stale `legacy` hits.
- **Full regression suite:** `pytest tests/unit`, `pytest tests/integration/test_ingestion_optimization.py tests/integration/test_partitions_integration.py`, `pytest tests/e2e`, `ruff check .`, `ruff format --check .`, and diff check verifying zero changes to `emailer.py`, templates, prompts, `ranker.py`, `summarizer.py`, and `postprocessor.py`.

## 7. Out of Scope

- Offline migration or re-indexing of the 14.9M-vector `legacy` ChromaDB database.
- External vector database server deployment (Qdrant/pgvector/Chroma HTTP server).
- CLI `search` subcommand (can be added later on top of `partitions.search_partitions()` if desired).
