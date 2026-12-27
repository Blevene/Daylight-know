# Monthly ChromaDB Partitioning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Route daily ChromaDB ingestion into bounded monthly persist directories (`YYYY-MM`, ~500k vectors / ~1 GiB max RAM), freeze the existing 14.9M-vector `data/chromadb` untouched as read-only `legacy`, auto-migrate `data/ingestion_ledger.db` to track each paper's `partition`, handle cross-partition revisions cleanly, and provide a federated `search_partitions()` helper.

**Architecture:** Introduce `partitions.py` (naming, traversal-safe path validation, symlink-aware directory resolution, newest-first listing, and single-embed federated search with ledger-backed stale-revision filtering), add `partition` with automatic `ALTER TABLE` migration to `ingestion_ledger.py`, add optional `persist_dir` to `vectorstore._get_collection()`, and route `ingest.py` writes/backfills/revisions through the active monthly partition without ever opening `legacy`.

**Tech Stack:** Python 3.10+, stdlib `sqlite3` / `re` / `pathlib` / `datetime`, `chromadb`, `pydantic-settings`, `PersistentMiniLMEmbedder`, `pytest`, `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-24-chroma-monthly-partitioning-design.md`

## Global Constraints

- **Preserve final digest output and email formatting:** Zero edits to `emailer.py`, `templates/`, `prompts/`, `ranker.py`, `summarizer.py`, `postprocessor.py`, `PaperAnalysis`, or `send_digest()`.
- **No bulk migration of legacy ChromaDB:** Keep existing `data/chromadb` untouched and frozen as read-only `legacy`. Daily ingestion never opens `legacy` when `chroma_partitioning_enabled=True`.
- **Keep large data off the root disk:** `settings.resolved_chroma_partitions_dir` resolves through `settings.chroma_persist_dir.resolve().parent / "chromadb_partitions"` unless overridden by `chroma_partitions_dir`.
- **In-place SQLite ledger migration:** Existing `data/ingestion_ledger.db` auto-migrates without data loss, tagging pre-existing rows `partition="legacy"`.
- **Enabled by default with opt-out:** `chroma_partitioning_enabled: bool = True`; no new third-party dependencies.
- **Never touch production `data/` in tests:** Every unit, integration, and e2e test operates strictly inside `tmp_path`.

## Review Focus

1. **Path traversal or malformed partition names (`"../etc"`, `"2026-13"`, `"2026-00"`):** `partition_path()` and `search_partitions(partitions=...)` must reject them with `ValueError` without touching the filesystem (pinned in Task 4: `test_partition_path_rejects_invalid_and_traversal_names`).
2. **Symlinked `chroma_persist_dir` (`./data/chromadb -> /tank/.../chromadb`):** `resolved_chroma_partitions_dir` must resolve through the symlink so partitions land on `/tank/.../chromadb_partitions`, not next to the symlink on the root disk (pinned in Task 1: `test_resolved_chroma_partitions_dir_follows_symlink`).
3. **Pre-existing `ingestion_ledger.db` lacking the `partition` column:** Opening it with `IngestionLedger` must run `ALTER TABLE` automatically, preserve existing rows with `partition="legacy"`, and accept new partitioned upserts (pinned in Task 2: `test_ledger_migrates_existing_db_without_partition_column`).
4. **Transient error deleting stale chunks from an older monthly partition during cross-month revision:** Must log a warning and still commit the new `active_partition` ledger row and return the paper as processed (pinned in Task 5: `test_cross_month_revision_prior_delete_error_still_commits_new_partition`).
5. **Empty partition or `count < n_results` during `search_partitions`:** Must skip empty/missing partitions and cap `n_results` to `collection.count()` so Chroma never raises `n_results > count` (pinned in Task 4: `test_search_partitions_skips_empty_and_caps_n_results`).

---

## File Structure

- **Create:** `src/digest_pipeline/partitions.py` — `LEGACY_PARTITION`, `active_partition_name()`, `partition_path()`, `list_partitions()`, `SearchHit`, `search_partitions()`.
- **Modify:** `src/digest_pipeline/config.py`, `.env.example` — `chroma_partitioning_enabled`, `chroma_partitions_dir`, `resolved_chroma_partitions_dir`.
- **Modify:** `src/digest_pipeline/ingestion_ledger.py` — `partition` column, `ALTER TABLE` auto-migration, `IngestionRecord.partition`, `upsert(..., partition=...)`.
- **Modify:** `src/digest_pipeline/vectorstore.py` — optional `persist_dir: Path | None = None` on `_get_collection()`.
- **Modify:** `src/digest_pipeline/ingest.py` — active monthly partition routing, cross-month revision cleanup, `"legacy"` no-open revision behavior, `partition=%s` logging.
- **Create Tests:** `tests/unit/test_partitions.py`, `tests/integration/test_partitions_integration.py`.
- **Modify Tests:** `tests/unit/test_config.py`, `tests/unit/test_ingestion_ledger.py`, `tests/unit/test_vectorstore.py`, `tests/unit/test_ingest.py`, `tests/integration/test_ingestion_optimization.py`.

---

### Task 1: Partition Configuration & Symlink-Aware Directory Resolution

**Files:**
- Modify: `src/digest_pipeline/config.py:35-42`
- Modify: `.env.example:15-20`
- Modify: `tests/unit/test_config.py`

**Interfaces:**
- Consumes: none.
- Produces on `Settings`:
  - `chroma_partitioning_enabled: bool = Field(default=True)`
  - `chroma_partitions_dir: Path | None = Field(default=None)`
  - `@property def resolved_chroma_partitions_dir(self) -> Path`

- [ ] **Step 1: Write the failing tests in `tests/unit/test_config.py`**

```python
def test_chroma_partitioning_defaults_and_override(tmp_path):
    s = Settings(
        _env_file=None,
        llm_api_key="test-key",
        chroma_persist_dir=tmp_path / "chromadb",
    )
    assert s.chroma_partitioning_enabled is True
    assert s.chroma_partitions_dir is None
    assert s.resolved_chroma_partitions_dir == (tmp_path / "chromadb_partitions").resolve()

    explicit = tmp_path / "custom_parts"
    s2 = Settings(
        _env_file=None,
        llm_api_key="test-key",
        chroma_persist_dir=tmp_path / "chromadb",
        chroma_partitions_dir=explicit,
    )
    assert s2.resolved_chroma_partitions_dir == explicit


def test_resolved_chroma_partitions_dir_follows_symlink(tmp_path):
    tank_dir = tmp_path / "tank" / "Daylight-know-data"
    target = tank_dir / "chromadb"
    target.mkdir(parents=True)
    local_data = tmp_path / "repo" / "data"
    local_data.mkdir(parents=True)
    link = local_data / "chromadb"
    link.symlink_to(target)

    s = Settings(_env_file=None, llm_api_key="test-key", chroma_persist_dir=link)
    assert s.resolved_chroma_partitions_dir == tank_dir.resolve() / "chromadb_partitions"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/unit/test_config.py -v`
Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'chroma_partitioning_enabled'`

- [ ] **Step 3: Add settings fields & property in `src/digest_pipeline/config.py` and document in `.env.example`**

Add `chroma_partitioning_enabled`, `chroma_partitions_dir`, and `resolved_chroma_partitions_dir` to `Settings`, and add `CHROMA_PARTITIONING_ENABLED="true"` plus commented `# CHROMA_PARTITIONS_DIR=""` under `# ── ChromaDB Settings` in `.env.example`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/config.py .env.example tests/unit/test_config.py
git commit -m "feat: add monthly ChromaDB partitioning settings and symlink-aware path resolution"
```

---

### Task 2: Partition-Aware SQLite Ledger & Auto-Migration

**Files:**
- Modify: `src/digest_pipeline/ingestion_ledger.py`
- Modify: `tests/unit/test_ingestion_ledger.py`

**Interfaces:**
- Consumes: none.
- Produces:
  - `DEFAULT_PARTITION = "legacy"`
  - `IngestionRecord.partition: str = DEFAULT_PARTITION`
  - `IngestionLedger.upsert(..., partition: str = DEFAULT_PARTITION) -> IngestionRecord`
  - Automatic `ALTER TABLE ingested_papers ADD COLUMN partition TEXT NOT NULL DEFAULT 'legacy'` on pre-existing SQLite databases lacking `partition`.

- [ ] **Step 1: Write the failing tests in `tests/unit/test_ingestion_ledger.py`**

```python
import sqlite3


def test_ledger_stores_and_updates_partition(tmp_path):
    db = tmp_path / "ledger.db"
    with IngestionLedger(db) as ledger:
        rec = ledger.upsert(
            canonical_paper_id="2612.00001",
            storage_paper_id="2612.00001",
            source="arxiv",
            content_fingerprint="pdf:1",
            chunker_version="v2",
            embedder_version="e1",
            chunk_count=10,
            status="stored",
            partition="2026-12",
        )
        assert rec.partition == "2026-12"

        updated = ledger.upsert(
            canonical_paper_id="2612.00001",
            storage_paper_id="2612.00001",
            source="arxiv",
            content_fingerprint="pdf:2",
            chunker_version="v2",
            embedder_version="e1",
            chunk_count=8,
            status="stored",
            partition="2027-01",
        )
        assert updated.partition == "2027-01"

    with IngestionLedger(db) as reopened:
        loaded = reopened.get("2612.00001")
        assert loaded is not None
        assert loaded.partition == "2027-01"


def test_ledger_migrates_existing_db_without_partition_column(tmp_path):
    db = tmp_path / "legacy_ledger.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE ingested_papers (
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
        )
        """
    )
    conn.execute(
        """
        INSERT INTO ingested_papers VALUES (
            '2612.37828', '2612.37828', 'arxiv', 'pdf:old', 'v2', 'e1', 66,
            'stored', '2026-12-24T12:00:00+00:00', '2026-12-24T12:00:00+00:00'
        )
        """
    )
    conn.commit()
    conn.close()

    with IngestionLedger(db) as ledger:
        existing = ledger.get("2612.37828")
        assert existing is not None
        assert existing.partition == "legacy"
        assert existing.chunk_count == 66

        new_rec = ledger.upsert(
            canonical_paper_id="2612.99999",
            storage_paper_id="2612.99999",
            source="arxiv",
            content_fingerprint="pdf:new",
            chunker_version="v2",
            embedder_version="e1",
            chunk_count=12,
            status="stored",
            partition="2026-12",
        )
        assert new_rec.partition == "2026-12"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/unit/test_ingestion_ledger.py -v`
Expected: FAIL with `TypeError: IngestionLedger.upsert() got an unexpected keyword argument 'partition'`

- [ ] **Step 3: Update `src/digest_pipeline/ingestion_ledger.py`**

Add `DEFAULT_PARTITION = "legacy"`, add `partition: str = DEFAULT_PARTITION` to `IngestionRecord`, include `partition TEXT NOT NULL DEFAULT 'legacy'` in `CREATE TABLE IF NOT EXISTS`, inspect `PRAGMA table_info(ingested_papers)` in `__init__` and execute `ALTER TABLE ingested_papers ADD COLUMN partition TEXT NOT NULL DEFAULT 'legacy'` when missing, and update `get()`, `get_many()`, `_row_to_record()`, and `upsert()` to read/write `partition`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_ingestion_ledger.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/ingestion_ledger.py tests/unit/test_ingestion_ledger.py
git commit -m "feat: add partition column and automatic migration to SQLite ingestion ledger"
```

---

### Task 3: Vector Store Custom `persist_dir` Support

**Files:**
- Modify: `src/digest_pipeline/vectorstore.py:45-54`
- Modify: `tests/unit/test_vectorstore.py`

**Interfaces:**
- Consumes: `chromadb.PersistentClient`.
- Produces:
  - `_get_collection(settings: Settings, *, persist_dir: Path | None = None) -> chromadb.Collection` (creates `target_dir` if needed, wraps errors in `VectorStoreError`).

- [ ] **Step 1: Write the failing test in `tests/unit/test_vectorstore.py`**

```python
from digest_pipeline.vectorstore import _get_collection


@patch("digest_pipeline.vectorstore.chromadb.PersistentClient")
def test_get_collection_uses_explicit_persist_dir(mock_client_cls, make_settings, tmp_path):
    custom_dir = tmp_path / "chromadb_partitions" / "2026-12"
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client

    _get_collection(make_settings(chroma_persist_dir=tmp_path / "legacy"), persist_dir=custom_dir)

    assert custom_dir.is_dir()
    mock_client_cls.assert_called_once_with(path=str(custom_dir))
    mock_client.get_or_create_collection.assert_called_once_with(name="research_digest")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_vectorstore.py -v`
Expected: FAIL with `TypeError: _get_collection() got an unexpected keyword argument 'persist_dir'`

- [ ] **Step 3: Update `_get_collection()` in `src/digest_pipeline/vectorstore.py`**

Accept `*, persist_dir: Path | None = None`, resolve `target_dir = persist_dir if persist_dir is not None else settings.chroma_persist_dir`, call `target_dir.mkdir(parents=True, exist_ok=True)` inside the `try` block before `chromadb.PersistentClient(path=str(target_dir))`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_vectorstore.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/vectorstore.py tests/unit/test_vectorstore.py
git commit -m "feat: allow _get_collection to open explicit partition persist directories"
```

---

### Task 4: Partition Helpers & Federated Search (`partitions.py`)

**Files:**
- Create: `src/digest_pipeline/partitions.py`
- Create: `tests/unit/test_partitions.py`

**Interfaces:**
- Consumes: `Settings` (`config.py`), `PersistentMiniLMEmbedder` (`embedder.py`), `IngestionLedger`, `canonicalize_paper_id` (`ingestion_ledger.py`), `_get_collection` (`vectorstore.py`).
- Produces:
  - `LEGACY_PARTITION = "legacy"`
  - `active_partition_name(now: datetime | None = None) -> str`
  - `partition_path(partition: str, settings: Settings) -> Path`
  - `list_partitions(settings: Settings, *, include_legacy: bool = False) -> list[str]`
  - `@dataclass(frozen=True) class SearchHit(doc_id: str, partition: str, distance: float, document: str, metadata: dict[str, Any])`
  - `search_partitions(query: str, settings: Settings, *, n_results: int = 10, partitions: list[str] | None = None, include_legacy: bool = False, where: dict[str, Any] | None = None, embedder: PersistentMiniLMEmbedder | None = None) -> list[SearchHit]`

- [ ] **Step 1: Write the failing tests in `tests/unit/test_partitions.py`**

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/unit/test_partitions.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'digest_pipeline.partitions'`

- [ ] **Step 3: Implement `src/digest_pipeline/partitions.py`**

Implement `LEGACY_PARTITION`, `active_partition_name()`, `partition_path()`, `list_partitions()`, `SearchHit`, and `search_partitions()` matching the spec §4.2 and Interfaces block above (including `_DOC_ID_SUFFIX_RE = re.compile(r"(?:_chunk_\d+|_unparseable)$")` for canonical paper ID derivation and fallback newest-partition dedup when no ledger exists).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_partitions.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/partitions.py tests/unit/test_partitions.py
git commit -m "feat: add monthly partition helpers and federated search_partitions"
```

---

### Task 5: Partitioned Ingestion Routing & Cross-Partition Revision Cleanup (`ingest.py`)

**Files:**
- Modify: `src/digest_pipeline/ingest.py`
- Modify: `tests/unit/test_ingest.py`

**Interfaces:**
- Consumes: `LEGACY_PARTITION`, `active_partition_name`, `partition_path` (`partitions.py`); `IngestionLedger.upsert(..., partition=...)` (`ingestion_ledger.py`); `_get_collection(settings, persist_dir=...)` (`vectorstore.py`).
- Produces: updated `ingest_papers_in_process()` routing active writes/backfills to the active monthly partition (or `legacy` when `chroma_partitioning_enabled=False`) and reconciling cross-month revisions without opening `legacy`.

- [ ] **Step 1: Write the failing tests in `tests/unit/test_ingest.py`**

```python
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
```

Also update `_settings()` in `tests/unit/test_ingest.py` to default `chroma_partitioning_enabled=False` for the pre-existing same-partition tests (which seed ledger rows with default `partition="legacy"` and assert same-partition deletion), while the 4 new tests above explicitly exercise `chroma_partitioning_enabled=True`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: FAIL (`AttributeError: module 'digest_pipeline.ingest' does not have the attribute 'active_partition_name'`)

- [ ] **Step 3: Implement partition routing & cross-partition reconciliation in `src/digest_pipeline/ingest.py`**

Update `ingest_papers_in_process()`:
- Resolve `(active_partition, active_dir)` once at start using `active_partition_name()` / `partition_path()` when `settings.chroma_partitioning_enabled` else `(LEGACY_PARTITION, settings.chroma_persist_dir)`.
- Open `_get_collection(settings, persist_dir=active_dir)` lazily.
- Pass `partition=active_partition` on every `ledger.upsert(...)` and include `partition=%s` in pre-check & completion logs.
- Update `_reconcile_obsolete_chunks(...)` to accept `active_partition`, `settings`, and a `prior_collections` cache dict:
  - Same partition (`prior.partition == active_partition`): reconcile in `collection` as before.
  - `prior.partition == LEGACY_PARTITION` and `active_partition != LEGACY_PARTITION`: return without opening `legacy`.
  - Different monthly partition: if `partition_path(prior.partition, settings).exists()`, open lazily via `_get_collection(settings, persist_dir=prior_dir)` (cached in `prior_collections`) and delete all prior IDs (`_unparseable`, `0..chunk_count-1`, or probed from 0), catching any exception with a warning log so committing the new `active_partition` ledger row still succeeds.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_ingest.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/digest_pipeline/ingest.py tests/unit/test_ingest.py
git commit -m "feat: route ingestion to monthly ChromaDB partitions with cross-partition revision cleanup"
```

---

### Task 6: Isolated Partition Integration Tests & Full Regression Suite

**Files:**
- Modify: `tests/integration/test_ingestion_optimization.py` (pass `chroma_partitioning_enabled=False` in the 2 tests that inspect `settings.chroma_persist_dir` directly)
- Create: `tests/integration/test_partitions_integration.py`

**Interfaces:**
- Consumes: `ingest_papers_in_process`, `ingest_papers`, `IngestionLedger`, `list_partitions`, `partition_path`, `search_partitions`, `chromadb.PersistentClient`, `reportlab`.
- Produces: isolated `@pytest.mark.integration` suite in `tmp_path` verifying multi-month ingestion + federated search, cross-month revision deletion, and legacy revision filtering without mutating legacy.

- [ ] **Step 1: Update the 2 direct-`chroma_persist_dir` assertions in `tests/integration/test_ingestion_optimization.py` and write `tests/integration/test_partitions_integration.py`**

Create 3 `@pytest.mark.integration` tests in `tests/integration/test_partitions_integration.py` using `reportlab` PDFs in `tmp_path`:
1. `test_multi_month_ingestion_and_federated_search`: ingest paper A with mocked `active_partition_name="2026-11"` and paper B with `"2026-12"`; assert `list_partitions(settings) == ["2026-12", "2026-11"]`, separate ChromaDB directories created, and `search_partitions(...)` returns relevant hits from both months sorted by ascending distance.
2. `test_cross_month_revision_moves_paper_and_cleans_prior_partition`: ingest paper P into `"2026-11"`, then overwrite its PDF with distinct content and ingest in `"2026-12"`; assert `"2026-11"` no longer contains any `P_chunk_*` IDs, `"2026-12"` contains the revised chunks, ledger `partition == "2026-12"`, and `search_partitions(...)` returns only the revised content.
3. `test_legacy_revision_leaves_legacy_untouched_and_filters_stale_hits`: seed a paper into monolithic `legacy` (`chroma_partitioning_enabled=False`), record `"legacy"` mtime/IDs, then overwrite PDF and ingest with `chroma_partitioning_enabled=True` in `"2026-12"` (via real subprocess `ingest_papers`? Or `ingest_papers_in_process` with patched `active_partition_name="2026-12"`); assert `legacy` still has its old chunk untouched, `"2026-12"` has the new chunk, ledger `partition == "2026-12"`, and `search_partitions(..., include_legacy=True)` returns ONLY the `"2026-12"` hit (stale `"legacy"` hit filtered out).

- [ ] **Step 2: Run the integration tests**

Run: `ANONYMIZED_TELEMETRY=False pytest tests/integration/test_ingestion_optimization.py tests/integration/test_partitions_integration.py -v`
Expected: PASS (7 passed)

- [ ] **Step 3: Run full verification suite & verify untouched email/report files**

Run:
```bash
ruff check .
ruff format --check .
pytest tests/unit -q
ANONYMIZED_TELEMETRY=False pytest tests/e2e -v
git diff --name-only b40e01b..HEAD
```
Expected:
- `ruff check .` and `ruff format --check .`: 0 errors.
- `pytest tests/unit`: all pass (0 failures).
- `pytest tests/e2e`: 7/7 pass.
- `git diff --name-only` confirms zero edits to `emailer.py`, `templates/`, `prompts/`, `ranker.py`, `summarizer.py`, or `postprocessor.py`.

- [ ] **Step 4: Commit integration tests**

```bash
git add tests/integration/test_ingestion_optimization.py tests/integration/test_partitions_integration.py
git commit -m "test: add isolated integration tests for monthly ChromaDB partitioning and federated search"
```
