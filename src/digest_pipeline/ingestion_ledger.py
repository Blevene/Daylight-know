"""Independent SQLite ledger tracking paper ingestion into ChromaDB.

Kept separate from ``data/seen_papers.json`` (digest email history) so that
papers stored in ChromaDB but excluded by ranking — or completed before a
mid-run interruption — are not re-extracted, re-chunked, or re-embedded on
subsequent runs while remaining eligible for digest selection.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from digest_pipeline.fetcher import Paper

if TYPE_CHECKING:
    from typing_extensions import Self

LEGACY_CHUNKER_VERSION = "legacy"
DEFAULT_PARTITION = "legacy"

_VERSION_SUFFIX_RE = re.compile(r"v\d+$")
_HASH_CHUNK_BYTES = 65_536
_SQLITE_IN_BATCH = 500


@dataclass(frozen=True)
class IngestionRecord:
    """Single row in the ingestion ledger."""

    canonical_paper_id: str
    storage_paper_id: str
    source: str
    content_fingerprint: str
    chunker_version: str
    embedder_version: str
    chunk_count: int | None
    status: str
    ingested_at: str
    updated_at: str
    partition: str = DEFAULT_PARTITION


def canonicalize_paper_id(paper_id: str, source: str = "arxiv") -> str:
    """Return a canonical paper identifier across revisions and arXiv/HF overlap."""
    if source in ("arxiv", "huggingface"):
        normalized = paper_id.removeprefix("hf_")
        return _VERSION_SUFFIX_RE.sub("", normalized)
    return paper_id


def compute_content_fingerprint(paper: Paper) -> str:
    """Compute a deterministic SHA-256 content fingerprint for *paper*.

    Hashes PDF bytes (streamed) when ``paper.pdf_path`` exists, otherwise hashes
    the UTF-8 abstract text.
    """
    if paper.pdf_path is not None:
        try:
            hasher = hashlib.sha256()
            with paper.pdf_path.open("rb") as fh:
                while chunk := fh.read(_HASH_CHUNK_BYTES):
                    hasher.update(chunk)
            return f"pdf:{hasher.hexdigest()}"
        except OSError:
            pass

    digest = hashlib.sha256(paper.abstract.encode("utf-8")).hexdigest()
    return f"abstract:{digest}"


def is_record_current(
    record: IngestionRecord,
    *,
    fingerprint: str,
    chunker_version: str,
    embedder_version: str,
) -> bool:
    """Return True if *record* already satisfies the current paper content and config."""
    # Never downgrade an already-stored full-text PDF to an abstract on a transient
    # PDF download or read failure.
    if (
        record.status == "stored"
        and record.content_fingerprint.startswith("pdf:")
        and fingerprint.startswith("abstract:")
    ):
        return True
    if record.content_fingerprint != fingerprint:
        return False
    if record.status == "unparseable":
        return True
    if record.chunker_version == LEGACY_CHUNKER_VERSION:
        return True
    return record.chunker_version == chunker_version and record.embedder_version == embedder_version


class IngestionLedger:
    """Crash-safe SQLite (WAL) persistence for ingested paper records."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            """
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
            )
            """
        )
        cols = {
            row[1] for row in self._conn.execute("PRAGMA table_info(ingested_papers)").fetchall()
        }
        if "partition" not in cols:
            self._conn.execute(
                f"ALTER TABLE ingested_papers ADD COLUMN partition TEXT NOT NULL DEFAULT '{DEFAULT_PARTITION}'"
            )
        self._conn.commit()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _row_to_record(row: tuple) -> IngestionRecord:
        return IngestionRecord(
            canonical_paper_id=row[0],
            storage_paper_id=row[1],
            source=row[2],
            content_fingerprint=row[3],
            chunker_version=row[4],
            embedder_version=row[5],
            chunk_count=row[6],
            status=row[7],
            ingested_at=row[8],
            updated_at=row[9],
            partition=row[10],
        )

    def get(self, canonical_paper_id: str) -> IngestionRecord | None:
        cur = self._conn.execute(
            """
            SELECT canonical_paper_id, storage_paper_id, source,
                   content_fingerprint, chunker_version, embedder_version,
                   chunk_count, status, ingested_at, updated_at, partition
            FROM ingested_papers
            WHERE canonical_paper_id = ?
            """,
            (canonical_paper_id,),
        )
        row = cur.fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_many(self, canonical_paper_ids: list[str]) -> dict[str, IngestionRecord]:
        if not canonical_paper_ids:
            return {}
        unique_ids = list(dict.fromkeys(canonical_paper_ids))
        results: dict[str, IngestionRecord] = {}
        for start in range(0, len(unique_ids), _SQLITE_IN_BATCH):
            batch = unique_ids[start : start + _SQLITE_IN_BATCH]
            placeholders = ",".join("?" for _ in batch)
            cur = self._conn.execute(
                f"""
                SELECT canonical_paper_id, storage_paper_id, source,
                       content_fingerprint, chunker_version, embedder_version,
                       chunk_count, status, ingested_at, updated_at, partition
                FROM ingested_papers
                WHERE canonical_paper_id IN ({placeholders})
                """,
                batch,
            )
            for row in cur.fetchall():
                rec = self._row_to_record(row)
                results[rec.canonical_paper_id] = rec
        return results

    def upsert(
        self,
        *,
        canonical_paper_id: str,
        storage_paper_id: str,
        source: str,
        content_fingerprint: str,
        chunker_version: str,
        embedder_version: str,
        chunk_count: int | None,
        status: str,
        partition: str = DEFAULT_PARTITION,
    ) -> IngestionRecord:
        now = datetime.now(timezone.utc).isoformat()
        existing = self.get(canonical_paper_id)
        ingested_at = existing.ingested_at if existing is not None else now

        self._conn.execute(
            """
            INSERT INTO ingested_papers (
                canonical_paper_id, storage_paper_id, source,
                content_fingerprint, chunker_version, embedder_version,
                chunk_count, status, ingested_at, updated_at, partition
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(canonical_paper_id) DO UPDATE SET
                storage_paper_id = excluded.storage_paper_id,
                source = excluded.source,
                content_fingerprint = excluded.content_fingerprint,
                chunker_version = excluded.chunker_version,
                embedder_version = excluded.embedder_version,
                chunk_count = excluded.chunk_count,
                status = excluded.status,
                updated_at = excluded.updated_at,
                partition = excluded.partition
            """,
            (
                canonical_paper_id,
                storage_paper_id,
                source,
                content_fingerprint,
                chunker_version,
                embedder_version,
                chunk_count,
                status,
                ingested_at,
                now,
                partition,
            ),
        )
        self._conn.commit()
        return IngestionRecord(
            canonical_paper_id=canonical_paper_id,
            storage_paper_id=storage_paper_id,
            source=source,
            content_fingerprint=content_fingerprint,
            chunker_version=chunker_version,
            embedder_version=embedder_version,
            chunk_count=chunk_count,
            status=status,
            ingested_at=ingested_at,
            updated_at=now,
            partition=partition,
        )
