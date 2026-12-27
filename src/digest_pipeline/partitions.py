"""Monthly ChromaDB partition helpers and federated search."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from digest_pipeline.config import Settings
from digest_pipeline.embedder import PersistentMiniLMEmbedder
from digest_pipeline.ingestion_ledger import IngestionLedger, canonicalize_paper_id
from digest_pipeline.vectorstore import _get_collection

LEGACY_PARTITION = "legacy"

_MONTHLY_PARTITION_RE = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")
_DOC_ID_SUFFIX_RE = re.compile(r"(?:_chunk_\d+|_unparseable)$")


@dataclass(frozen=True)
class SearchHit:
    """Single search result returned by :func:`search_partitions`."""

    doc_id: str
    partition: str
    distance: float
    document: str
    metadata: dict[str, Any]


def active_partition_name(now: datetime | None = None) -> str:
    """Return the active UTC monthly partition name (``YYYY-MM``)."""
    ts = datetime.now(timezone.utc) if now is None else now
    if ts.tzinfo is not None:
        ts = ts.astimezone(timezone.utc)
    return ts.strftime("%Y-%m")


def partition_path(partition: str, settings: Settings) -> Path:
    """Resolve and validate the filesystem path for *partition*."""
    if partition == LEGACY_PARTITION:
        return settings.chroma_persist_dir
    if _MONTHLY_PARTITION_RE.fullmatch(partition):
        return settings.resolved_chroma_partitions_dir / partition
    raise ValueError(f"Invalid partition name: {partition!r}")


def list_partitions(settings: Settings, *, include_legacy: bool = False) -> list[str]:
    """List available monthly partition names newest-first, optionally appending ``legacy``."""
    parts_dir = settings.resolved_chroma_partitions_dir
    partitions: list[str] = []
    if parts_dir.is_dir():
        partitions = sorted(
            (
                entry.name
                for entry in parts_dir.iterdir()
                if entry.is_dir() and _MONTHLY_PARTITION_RE.fullmatch(entry.name)
            ),
            reverse=True,
        )
    if include_legacy and settings.chroma_persist_dir.exists():
        partitions.append(LEGACY_PARTITION)
    return partitions


def _canonical_id_for_hit(hit: SearchHit) -> str:
    raw_id = _DOC_ID_SUFFIX_RE.sub("", hit.doc_id)
    source = str(hit.metadata.get("source") or "arxiv")
    return canonicalize_paper_id(raw_id, source)


def search_partitions(
    query: str,
    settings: Settings,
    *,
    n_results: int = 10,
    partitions: list[str] | None = None,
    include_legacy: bool = False,
    where: dict[str, Any] | None = None,
    embedder: PersistentMiniLMEmbedder | None = None,
) -> list[SearchHit]:
    """Search across monthly ChromaDB partitions (and optionally ``legacy``).

    Embeds *query* once, queries each existing non-empty partition, drops stale
    revisions contradicted by the ingestion ledger, deduplicates duplicate
    ``doc_id`` values in favor of the earliest-listed (newest) partition, and
    returns the closest *n_results* hits sorted by ascending distance.
    """
    if not query.strip() or n_results <= 0:
        return []

    raw_names = (
        list(dict.fromkeys(partitions))
        if partitions is not None
        else list_partitions(settings, include_legacy=include_legacy)
    )
    targets = [(name, partition_path(name, settings)) for name in raw_names]
    existing_targets = [(name, path) for name, path in targets if path.exists()]
    if not existing_targets:
        return []

    active_embedder = embedder if embedder is not None else PersistentMiniLMEmbedder()
    query_embeddings = active_embedder.embed([query])

    partition_rank = {name: idx for idx, (name, _) in enumerate(existing_targets)}
    candidates: list[SearchHit] = []

    for part_name, path in existing_targets:
        collection = _get_collection(settings, persist_dir=path)
        count = collection.count()
        if count == 0:
            continue

        query_kwargs: dict[str, Any] = {
            "query_embeddings": query_embeddings,
            "n_results": min(n_results, count),
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            query_kwargs["where"] = where

        result = collection.query(**query_kwargs)
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        for idx, doc_id in enumerate(ids):
            doc = documents[idx] if idx < len(documents) and documents[idx] is not None else ""
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] is not None else {}
            dist = float(distances[idx]) if idx < len(distances) else float("inf")
            candidates.append(
                SearchHit(
                    doc_id=doc_id,
                    partition=part_name,
                    distance=dist,
                    document=doc,
                    metadata=dict(meta),
                )
            )

    if candidates and settings.ingestion_ledger_path.exists():
        canonical_ids = [_canonical_id_for_hit(hit) for hit in candidates]
        with IngestionLedger(settings.ingestion_ledger_path) as ledger:
            records = ledger.get_many(canonical_ids)
        filtered = [
            hit
            for hit, cid in zip(candidates, canonical_ids, strict=True)
            if (rec := records.get(cid)) is None or rec.partition == hit.partition
        ]
    else:
        filtered = candidates

    best_by_doc_id: dict[str, SearchHit] = {}
    for hit in filtered:
        existing = best_by_doc_id.get(hit.doc_id)
        if existing is None or partition_rank[hit.partition] < partition_rank[existing.partition]:
            best_by_doc_id[hit.doc_id] = hit

    deduped = list(best_by_doc_id.values())
    deduped.sort(key=lambda h: (h.distance, partition_rank[h.partition], h.doc_id))
    return deduped[:n_results]
