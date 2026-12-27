"""ChromaDB vector store for chunk storage and retrieval.

EARS coverage
─────────────
- Ubiquitous 2.1-3: store chunks with embeddings and metadata in ChromaDB.
- Unwanted 2.4-3: halt and alert on ChromaDB connection failure.
- Data schema §3: enforce the defined metadata mapping.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from digest_pipeline.chunker import TextChunk
from digest_pipeline.config import Settings
from digest_pipeline.fetcher import Paper

logger = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """Raised when ChromaDB is unreachable (EARS 2.4-3)."""


@dataclass
class StoredChunk:
    doc_id: str
    source: str
    title: str
    authors: str
    url: str
    published_date: str
    chunk_index: int
    text: str
    categories: str = ""
    upvotes: int = 0
    fields_of_study: str = ""


def _get_collection(
    settings: Settings,
    *,
    persist_dir: Path | None = None,
) -> chromadb.Collection:
    target_dir = persist_dir if persist_dir is not None else settings.chroma_persist_dir
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(target_dir))
        collection = client.get_or_create_collection(name=settings.chroma_collection)
    except Exception as exc:
        msg = f"ChromaDB connection failed: {exc}"
        logger.critical(msg)
        raise VectorStoreError(msg) from exc
    return collection


def store_chunks(
    paper: Paper,
    chunks: list[TextChunk],
    settings: Settings,
    *,
    collection: chromadb.Collection | None = None,
    embeddings: Sequence[Any] | None = None,
) -> list[StoredChunk]:
    """Persist *chunks* for *paper* into ChromaDB.

    Each chunk is stored with the metadata schema defined in §3 of the
    design document.  The ``source`` field is read from ``paper.source``.
    When *embeddings* is provided, ChromaDB skips invoking its default
    embedding function.  If ChromaDB is unreachable, ``VectorStoreError``
    is raised (EARS 2.4-3).
    """
    if not chunks:
        return []

    if collection is None:
        collection = _get_collection(settings)

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []
    stored: list[StoredChunk] = []

    for chunk in chunks:
        doc_id = f"{paper.paper_id}_chunk_{chunk.chunk_index}"
        metadata = {
            "source": paper.source,
            "title": paper.title,
            "authors": ", ".join(paper.authors),
            "url": paper.url,
            "published_date": paper.published.isoformat(),
            "chunk_index": chunk.chunk_index,
            "categories": ", ".join(paper.categories),
            "upvotes": paper.upvotes,
            "fields_of_study": ", ".join(paper.fields_of_study),
        }
        ids.append(doc_id)
        documents.append(chunk.text)
        metadatas.append(metadata)
        stored.append(
            StoredChunk(
                doc_id=doc_id,
                source=paper.source,
                title=paper.title,
                authors=metadata["authors"],
                url=paper.url,
                published_date=metadata["published_date"],
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                categories=metadata["categories"],
                upvotes=paper.upvotes,
                fields_of_study=metadata["fields_of_study"],
            )
        )

    upsert_kwargs: dict[str, Any] = {
        "ids": ids,
        "documents": documents,
        "metadatas": metadatas,
    }
    if embeddings is not None:
        upsert_kwargs["embeddings"] = embeddings

    collection.upsert(**upsert_kwargs)
    logger.info("Stored %d chunks for paper %s.", len(stored), paper.paper_id)
    return stored


def store_unparseable(
    paper: Paper,
    settings: Settings,
    *,
    collection: chromadb.Collection | None = None,
    embeddings: Sequence[Any] | None = None,
) -> None:
    """Record an unparseable document in ChromaDB with a flag (EARS 2.4-2)."""
    if collection is None:
        collection = _get_collection(settings)
    doc_id = f"{paper.paper_id}_unparseable"
    upsert_kwargs: dict[str, Any] = {
        "ids": [doc_id],
        "documents": ["[unparseable]"],
        "metadatas": [
            {
                "source": paper.source,
                "title": paper.title,
                "authors": ", ".join(paper.authors),
                "url": paper.url,
                "published_date": paper.published.isoformat(),
                "chunk_index": -1,
                "unparseable": True,
                "categories": ", ".join(paper.categories),
                "upvotes": paper.upvotes,
                "fields_of_study": ", ".join(paper.fields_of_study),
            }
        ],
    }
    if embeddings is not None:
        upsert_kwargs["embeddings"] = embeddings

    collection.upsert(**upsert_kwargs)
    logger.warning("Flagged paper %s as unparseable in ChromaDB.", paper.paper_id)


def check_existing_papers(
    paper_ids: list[str],
    collection: chromadb.Collection,
    *,
    batch_size: int = 250,
) -> dict[str, str]:
    """Probe ChromaDB by ID for papers already stored prior to ledger deployment.

    Checks ``{pid}_chunk_0`` and ``{pid}_unparseable`` using ``include=[]`` so
    no documents, embeddings, or metadata are materialized.  Returns a mapping
    ``{paper_id: "stored" | "unparseable"}`` (preferring ``"stored"``).
    """
    if not paper_ids:
        return {}

    unique_ids = list(dict.fromkeys(paper_ids))
    found: dict[str, str] = {}

    for start in range(0, len(unique_ids), batch_size):
        batch = unique_ids[start : start + batch_size]
        probe_ids: list[str] = []
        for pid in batch:
            probe_ids.append(f"{pid}_chunk_0")
            probe_ids.append(f"{pid}_unparseable")

        result = collection.get(ids=probe_ids, include=[])
        existing_set = set(result.get("ids") or [])

        for pid in batch:
            if f"{pid}_chunk_0" in existing_set:
                found[pid] = "stored"
            elif f"{pid}_unparseable" in existing_set:
                found[pid] = "unparseable"

    return found


def delete_ids(ids: list[str], collection: chromadb.Collection) -> None:
    """Delete specific document IDs from *collection* (no-op on empty list)."""
    if not ids:
        return
    collection.delete(ids=ids)
