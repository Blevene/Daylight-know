"""Decoupled producer/consumer ingestion engine with SQLite ledger & Chroma backfill.

Architecture
────────────
1. Upfront pre-check: deduplicate intra-batch canonical IDs, compute SHA-256
   content fingerprints, and query the independent SQLite ingestion ledger.
2. Lazy Chroma open: if every paper is already satisfied by the ledger, exit
   immediately without opening ChromaDB, Chonkie, or ONNX.
3. Batched Chroma backfill: probe ledger misses in one ``collection.get`` call
   and backfill ``legacy`` ledger rows so pre-deployment papers are not
   re-indexed.
4. Stage A (bounded ``ThreadPoolExecutor``): extract PDF text (closing
   ``PdfReader`` immediately) and run normalized semantic chunking, pushing
   lightweight prepared items into a bounded ``queue.Queue``.
5. Stage B (main thread): consume from the queue with a single warmed
   ``PersistentMiniLMEmbedder``, upsert explicit embeddings into ChromaDB,
   reconcile obsolete chunk IDs on revisions strictly after replacement
   succeeds, and commit each paper atomically to the SQLite ledger.
"""

from __future__ import annotations

import concurrent.futures
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import chromadb

from digest_pipeline.chunker import (
    TextChunk,
    _get_chunker,
    chunk_text_with_stats,
    chunker_version,
)
from digest_pipeline.config import Settings
from digest_pipeline.embedder import (
    EMBEDDER_VERSION,
    PersistentMiniLMEmbedder,
    get_minilm_token_counter,
)
from digest_pipeline.extractor import extract_text
from digest_pipeline.fetcher import Paper
from digest_pipeline.ingestion_ledger import (
    LEGACY_CHUNKER_VERSION,
    IngestionLedger,
    IngestionRecord,
    canonicalize_paper_id,
    compute_content_fingerprint,
    is_record_current,
)
from digest_pipeline.partitions import (
    LEGACY_PARTITION,
    active_partition_name,
    partition_path,
)
from digest_pipeline.vectorstore import (
    VectorStoreError,
    _get_collection,
    check_existing_papers,
    delete_ids,
    store_chunks,
    store_unparseable,
)

logger = logging.getLogger(__name__)

_CONSECUTIVE_FAILURE_LIMIT = 5
_LEGACY_PROBE_BATCH = 256
_QUEUE_POLL_SECONDS = 0.1
_SENTINEL = object()


@dataclass
class IngestionStats:
    """Aggregate counters and wall-clock duration for an ingestion run."""

    total: int = 0
    processed: int = 0
    newly_ingested: int = 0
    skipped_ledger: int = 0
    skipped_chroma: int = 0
    revisions: int = 0
    unparseable: int = 0
    failed: int = 0
    total_chunks: int = 0
    wall_s: float = 0.0


@dataclass
class IngestionResult:
    """Processed papers (eligible for ranking/digest) plus run statistics."""

    processed_papers: list[Paper]
    stats: IngestionStats


@dataclass
class _WorkItem:
    paper: Paper
    canonical_id: str
    fingerprint: str
    prior_record: IngestionRecord | None


@dataclass
class _PreparedItem:
    work: _WorkItem
    chunks: list[TextChunk]
    raw_chunk_count: int
    status: str  # "ready" | "unparseable" | "skipped_empty" | "error"
    extract_s: float
    chunk_s: float
    error: str | None = None


def _delete_probed_chunks(
    storage_paper_id: str,
    *,
    start_index: int,
    collection: chromadb.Collection,
    batch_size: int = _LEGACY_PROBE_BATCH,
) -> None:
    """Probe contiguous chunk IDs from *start_index* until empty and delete all found."""
    to_delete: list[str] = []
    idx = start_index
    while True:
        probe_ids = [f"{storage_paper_id}_chunk_{i}" for i in range(idx, idx + batch_size)]
        res = collection.get(ids=probe_ids, include=[])
        found = list(res.get("ids") or [])
        if not found:
            break
        to_delete.extend(found)
        idx += batch_size
    if to_delete:
        delete_ids(to_delete, collection)


def _reconcile_obsolete_chunks(
    *,
    paper_id: str,
    new_chunk_count: int,
    new_status: str,
    prior: IngestionRecord | None,
    collection: chromadb.Collection,
    active_partition: str,
    settings: Settings,
    prior_collections: dict[str, chromadb.Collection],
) -> None:
    """Delete stale ChromaDB document IDs after a replacement upsert has succeeded."""
    if prior is None:
        return

    old_id = prior.storage_paper_id

    if prior.partition != active_partition:
        if prior.partition == LEGACY_PARTITION:
            logger.debug(
                "Skipping legacy partition cleanup for revised paper %s (now in %s).",
                paper_id,
                active_partition,
            )
            return

        try:
            prior_dir = partition_path(prior.partition, settings)
            if not prior_dir.exists():
                logger.debug(
                    "Prior partition directory %s missing for revised paper %s; skipping cleanup.",
                    prior_dir,
                    paper_id,
                )
                return

            prior_coll = prior_collections.get(prior.partition)
            if prior_coll is None:
                prior_coll = _get_collection(settings, persist_dir=prior_dir)
                prior_collections[prior.partition] = prior_coll

            if prior.status == "unparseable":
                delete_ids([f"{old_id}_unparseable"], prior_coll)
            elif prior.status == "stored":
                if prior.chunk_count is not None:
                    delete_ids(
                        [f"{old_id}_chunk_{i}" for i in range(prior.chunk_count)],
                        prior_coll,
                    )
                else:
                    _delete_probed_chunks(old_id, start_index=0, collection=prior_coll)
        except Exception:
            logger.warning(
                "Failed to delete obsolete chunks for paper %s from prior partition %s; "
                "proceeding with ledger update to %s.",
                paper_id,
                prior.partition,
                active_partition,
                exc_info=True,
            )
        return

    if new_status == "stored":
        if prior.status == "unparseable":
            delete_ids([f"{old_id}_unparseable"], collection)
            return

        if old_id != paper_id:
            if prior.chunk_count is not None:
                delete_ids(
                    [f"{old_id}_chunk_{i}" for i in range(prior.chunk_count)],
                    collection,
                )
            else:
                _delete_probed_chunks(old_id, start_index=0, collection=collection)
            return

        # Same storage_paper_id
        if prior.chunk_count is not None:
            if new_chunk_count < prior.chunk_count:
                delete_ids(
                    [f"{old_id}_chunk_{i}" for i in range(new_chunk_count, prior.chunk_count)],
                    collection,
                )
        else:
            _delete_probed_chunks(old_id, start_index=new_chunk_count, collection=collection)
        return

    if new_status == "unparseable":
        if prior.status == "unparseable":
            if old_id != paper_id:
                delete_ids([f"{old_id}_unparseable"], collection)
        elif prior.status == "stored":
            if prior.chunk_count is not None:
                delete_ids(
                    [f"{old_id}_chunk_{i}" for i in range(prior.chunk_count)],
                    collection,
                )
            else:
                _delete_probed_chunks(old_id, start_index=0, collection=collection)


def _prepare_work_item(
    work: _WorkItem,
    settings: Settings,
    token_counter: Callable[[str], int],
) -> _PreparedItem:
    """Stage A worker task: extract text (closing PdfReader) and normalize chunks."""
    paper = work.paper
    t_ext = time.monotonic()

    try:
        if paper.pdf_path is not None:
            extraction = extract_text(paper.pdf_path, paper.paper_id)
            extract_s = time.monotonic() - t_ext
            if not extraction.parseable:
                return _PreparedItem(
                    work=work,
                    chunks=[],
                    raw_chunk_count=0,
                    status="unparseable",
                    extract_s=extract_s,
                    chunk_s=0.0,
                )
            text = extraction.text
        else:
            extract_s = time.monotonic() - t_ext
            text = paper.abstract
            if not text or not text.strip():
                logger.warning("Paper %s has no PDF and no abstract — skipping.", paper.paper_id)
                return _PreparedItem(
                    work=work,
                    chunks=[],
                    raw_chunk_count=0,
                    status="skipped_empty",
                    extract_s=extract_s,
                    chunk_s=0.0,
                )

        t_chunk = time.monotonic()
        chunks, raw_count = chunk_text_with_stats(
            text,
            target_tokens=settings.chunk_target_tokens,
            max_tokens=settings.chunk_max_tokens,
            token_counter=token_counter,
            paper_id=paper.paper_id,
        )
        chunk_s = time.monotonic() - t_chunk
        del text  # drop raw text promptly before queuing

        if not chunks:
            return _PreparedItem(
                work=work,
                chunks=[],
                raw_chunk_count=raw_count,
                status="unparseable",
                extract_s=extract_s,
                chunk_s=chunk_s,
            )

        return _PreparedItem(
            work=work,
            chunks=chunks,
            raw_chunk_count=raw_count,
            status="ready",
            extract_s=extract_s,
            chunk_s=chunk_s,
        )
    except Exception as exc:
        logger.exception("Unexpected extraction/chunking error for paper %s.", paper.paper_id)
        return _PreparedItem(
            work=work,
            chunks=[],
            raw_chunk_count=0,
            status="error",
            extract_s=time.monotonic() - t_ext,
            chunk_s=0.0,
            error=str(exc),
        )


def _put_with_stop(
    work_queue: queue.Queue[object],
    item: object,
    stop_event: threading.Event,
) -> bool:
    """Put *item* onto bounded *work_queue*, aborting promptly if *stop_event* is set."""
    while not stop_event.is_set():
        try:
            work_queue.put(item, timeout=_QUEUE_POLL_SECONDS)
            return True
        except queue.Full:
            continue
    return False


def _run_stage_a(
    work_items: list[_WorkItem],
    settings: Settings,
    token_counter: Callable[[str], int],
    work_queue: queue.Queue[object],
    stop_event: threading.Event,
) -> None:
    """Stage A producer loop with bounded in-flight futures."""
    workers = max(1, settings.pipeline_ingest_workers)
    max_inflight = max(2, workers * 2)

    try:
        if workers <= 1:
            for item in work_items:
                if stop_event.is_set():
                    break
                prepared = _prepare_work_item(item, settings, token_counter)
                if not _put_with_stop(work_queue, prepared, stop_event):
                    break
            return

        item_iter = iter(work_items)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            in_flight: set[concurrent.futures.Future[_PreparedItem]] = set()

            def _submit_next() -> bool:
                try:
                    next_item = next(item_iter)
                except StopIteration:
                    return False
                in_flight.add(
                    executor.submit(_prepare_work_item, next_item, settings, token_counter)
                )
                return True

            for _ in range(min(max_inflight, len(work_items))):
                if stop_event.is_set() or not _submit_next():
                    break

            while in_flight:
                if stop_event.is_set():
                    for fut in in_flight:
                        fut.cancel()
                    break

                done, in_flight = concurrent.futures.wait(
                    in_flight,
                    timeout=_QUEUE_POLL_SECONDS,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )

                for fut in done:
                    if stop_event.is_set():
                        break
                    prepared = fut.result()
                    if not _put_with_stop(work_queue, prepared, stop_event):
                        break
                    if not stop_event.is_set():
                        _submit_next()
    finally:
        # Always deliver sentinel so Stage B terminates cleanly.
        while True:
            try:
                work_queue.put(_SENTINEL, timeout=_QUEUE_POLL_SECONDS)
                break
            except queue.Full:
                if stop_event.is_set():
                    try:
                        work_queue.get_nowait()
                    except queue.Empty:
                        pass


def ingest_papers_in_process(papers: list[Paper], settings: Settings) -> IngestionResult:
    """Run the full ingestion pipeline in the current process."""
    t_start = time.monotonic()
    stats = IngestionStats(total=len(papers))

    if not papers:
        return IngestionResult(processed_papers=[], stats=stats)

    if settings.chroma_partitioning_enabled:
        active_partition = active_partition_name()
        active_dir = partition_path(active_partition, settings)
    else:
        active_partition = LEGACY_PARTITION
        active_dir = settings.chroma_persist_dir

    active_chunker_ver = chunker_version(
        settings.chunk_target_tokens,
        settings.chunk_max_tokens,
    )
    processed: list[Paper] = []

    with IngestionLedger(settings.ingestion_ledger_path) as ledger:
        # ── Step 1: Intra-batch canonical dedup & fingerprint ────
        deduped_entries: list[tuple[Paper, str, str]] = []
        seen_canonical: set[str] = set()
        for paper in papers:
            canonical_id = canonicalize_paper_id(paper.paper_id, paper.source)
            if canonical_id in seen_canonical:
                logger.info(
                    "Skipping duplicate canonical paper %s (%s) in batch.",
                    paper.paper_id,
                    canonical_id,
                )
                continue
            seen_canonical.add(canonical_id)
            fp = compute_content_fingerprint(paper)
            deduped_entries.append((paper, canonical_id, fp))

        existing_records = ledger.get_many([cid for _, cid, _ in deduped_entries])

        revisions: list[_WorkItem] = []
        ledger_misses: list[tuple[Paper, str, str]] = []

        for paper, canonical_id, fp in deduped_entries:
            rec = existing_records.get(canonical_id)
            if rec is None:
                ledger_misses.append((paper, canonical_id, fp))
                continue

            if is_record_current(
                rec,
                fingerprint=fp,
                chunker_version=active_chunker_ver,
                embedder_version=EMBEDDER_VERSION,
            ):
                stats.skipped_ledger += 1
                if rec.status == "stored":
                    processed.append(paper)
                continue

            revisions.append(
                _WorkItem(
                    paper=paper,
                    canonical_id=canonical_id,
                    fingerprint=fp,
                    prior_record=rec,
                )
            )
            stats.revisions += 1

        # ── Step 2: Lazy Chroma open & batched backfill ──────────
        if not revisions and not ledger_misses:
            stats.processed = len(processed)
            stats.wall_s = time.monotonic() - t_start
            logger.info(
                "Ingestion pre-check: partition=%s total=%d ledger_hits=%d chroma_backfills=0 "
                "revisions=0 to_ingest=0",
                active_partition,
                stats.total,
                stats.skipped_ledger,
            )
            logger.info(
                "Ingestion complete: partition=%s processed=%d newly_ingested=0 skipped_ledger=%d "
                "skipped_chroma=0 unparseable=0 failed=0 total_chunks=0 wall_s=%.2f",
                active_partition,
                stats.processed,
                stats.skipped_ledger,
                stats.wall_s,
            )
            return IngestionResult(processed_papers=processed, stats=stats)

        collection = _get_collection(settings, persist_dir=active_dir)
        prior_collections: dict[str, chromadb.Collection] = {}

        work_items: list[_WorkItem] = list(revisions)
        if ledger_misses:
            chroma_hits = check_existing_papers(
                [p.paper_id for p, _, _ in ledger_misses],
                collection,
            )
            for paper, canonical_id, fp in ledger_misses:
                chroma_status = chroma_hits.get(paper.paper_id)
                if chroma_status is not None:
                    ledger.upsert(
                        canonical_paper_id=canonical_id,
                        storage_paper_id=paper.paper_id,
                        source=paper.source,
                        content_fingerprint=fp,
                        chunker_version=LEGACY_CHUNKER_VERSION,
                        embedder_version=EMBEDDER_VERSION,
                        chunk_count=None if chroma_status == "stored" else 0,
                        status=chroma_status,
                        partition=active_partition,
                    )
                    stats.skipped_chroma += 1
                    if chroma_status == "stored":
                        processed.append(paper)
                else:
                    work_items.append(
                        _WorkItem(
                            paper=paper,
                            canonical_id=canonical_id,
                            fingerprint=fp,
                            prior_record=None,
                        )
                    )

        logger.info(
            "Ingestion pre-check: partition=%s total=%d ledger_hits=%d chroma_backfills=%d "
            "revisions=%d to_ingest=%d",
            active_partition,
            stats.total,
            stats.skipped_ledger,
            stats.skipped_chroma,
            stats.revisions,
            len(work_items),
        )

        if not work_items:
            stats.processed = len(processed)
            stats.wall_s = time.monotonic() - t_start
            logger.info(
                "Ingestion complete: partition=%s processed=%d newly_ingested=0 skipped_ledger=%d "
                "skipped_chroma=%d unparseable=0 failed=0 total_chunks=0 wall_s=%.2f",
                active_partition,
                stats.processed,
                stats.skipped_ledger,
                stats.skipped_chroma,
                stats.wall_s,
            )
            return IngestionResult(processed_papers=processed, stats=stats)

        # ── Step 3: Warm chunker, token counter & ONNX session ───
        _get_chunker()
        token_counter = get_minilm_token_counter()
        embedder = PersistentMiniLMEmbedder()
        embedder.warmup()

        # ── Step 4: Bounded Stage A → Queue → Stage B ────────────
        workers = max(1, settings.pipeline_ingest_workers)
        queue_size = settings.pipeline_ingest_queue_size or max(2, workers * 2)
        work_queue: queue.Queue[object] = queue.Queue(maxsize=queue_size)
        stop_event = threading.Event()

        producer = threading.Thread(
            target=_run_stage_a,
            args=(work_items, settings, token_counter, work_queue, stop_event),
            name="ingest-stage-a",
            daemon=True,
        )
        producer.start()

        consecutive_failures = 0

        try:
            while True:
                item = work_queue.get()
                if item is _SENTINEL:
                    break

                assert isinstance(item, _PreparedItem)
                paper = item.work.paper

                if item.status == "skipped_empty":
                    logger.info(
                        "Paper %s: status=skipped_empty raw_chunks=0 chunks=0 "
                        "extract_s=%.3f chunk_s=%.3f embed_s=0.000 upsert_s=0.000 total_s=%.3f",
                        paper.paper_id,
                        item.extract_s,
                        item.chunk_s,
                        item.extract_s + item.chunk_s,
                    )
                    continue

                if item.status == "error":
                    stats.failed += 1
                    consecutive_failures += 1
                    logger.info(
                        "Paper %s: status=error raw_chunks=0 chunks=0 "
                        "extract_s=%.3f chunk_s=%.3f embed_s=0.000 upsert_s=0.000 total_s=%.3f",
                        paper.paper_id,
                        item.extract_s,
                        item.chunk_s,
                        item.extract_s + item.chunk_s,
                    )
                elif item.status == "unparseable":
                    t_emb = time.monotonic()
                    try:
                        embeddings = embedder.embed(["[unparseable]"])
                        embed_s = time.monotonic() - t_emb
                        t_ups = time.monotonic()
                        store_unparseable(
                            paper,
                            settings,
                            collection=collection,
                            embeddings=embeddings,
                        )
                        upsert_s = time.monotonic() - t_ups
                        _reconcile_obsolete_chunks(
                            paper_id=paper.paper_id,
                            new_chunk_count=0,
                            new_status="unparseable",
                            prior=item.work.prior_record,
                            collection=collection,
                            active_partition=active_partition,
                            settings=settings,
                            prior_collections=prior_collections,
                        )
                        ledger.upsert(
                            canonical_paper_id=item.work.canonical_id,
                            storage_paper_id=paper.paper_id,
                            source=paper.source,
                            content_fingerprint=item.work.fingerprint,
                            chunker_version=active_chunker_ver,
                            embedder_version=EMBEDDER_VERSION,
                            chunk_count=0,
                            status="unparseable",
                            partition=active_partition,
                        )
                        stats.unparseable += 1
                        total_s = item.extract_s + item.chunk_s + embed_s + upsert_s
                        logger.info(
                            "Paper %s: status=unparseable raw_chunks=%d chunks=0 "
                            "extract_s=%.3f chunk_s=%.3f embed_s=%.3f upsert_s=%.3f total_s=%.3f",
                            paper.paper_id,
                            item.raw_chunk_count,
                            item.extract_s,
                            item.chunk_s,
                            embed_s,
                            upsert_s,
                            total_s,
                        )
                    except (VectorStoreError, Exception):
                        logger.exception(
                            "ChromaDB store failed for unparseable paper %s.",
                            paper.paper_id,
                        )
                        stats.failed += 1
                        consecutive_failures += 1
                else:
                    # status == "ready"
                    t_emb = time.monotonic()
                    try:
                        embeddings = embedder.embed([c.text for c in item.chunks])
                        embed_s = time.monotonic() - t_emb
                        t_ups = time.monotonic()
                        store_chunks(
                            paper,
                            item.chunks,
                            settings,
                            collection=collection,
                            embeddings=embeddings,
                        )
                        upsert_s = time.monotonic() - t_ups
                        _reconcile_obsolete_chunks(
                            paper_id=paper.paper_id,
                            new_chunk_count=len(item.chunks),
                            new_status="stored",
                            prior=item.work.prior_record,
                            collection=collection,
                            active_partition=active_partition,
                            settings=settings,
                            prior_collections=prior_collections,
                        )
                        ledger.upsert(
                            canonical_paper_id=item.work.canonical_id,
                            storage_paper_id=paper.paper_id,
                            source=paper.source,
                            content_fingerprint=item.work.fingerprint,
                            chunker_version=active_chunker_ver,
                            embedder_version=EMBEDDER_VERSION,
                            chunk_count=len(item.chunks),
                            status="stored",
                            partition=active_partition,
                        )
                        processed.append(paper)
                        stats.newly_ingested += 1
                        stats.total_chunks += len(item.chunks)
                        consecutive_failures = 0
                        total_s = item.extract_s + item.chunk_s + embed_s + upsert_s
                        logger.info(
                            "Paper %s: status=stored raw_chunks=%d chunks=%d "
                            "extract_s=%.3f chunk_s=%.3f embed_s=%.3f upsert_s=%.3f total_s=%.3f",
                            paper.paper_id,
                            item.raw_chunk_count,
                            len(item.chunks),
                            item.extract_s,
                            item.chunk_s,
                            embed_s,
                            upsert_s,
                            total_s,
                        )
                    except (VectorStoreError, Exception):
                        logger.exception("Ingestion store failed for paper %s.", paper.paper_id)
                        stats.failed += 1
                        consecutive_failures += 1

                if consecutive_failures >= _CONSECUTIVE_FAILURE_LIMIT:
                    logger.critical(
                        "%d consecutive ingestion failures — likely systemic. "
                        "Cancelling remaining.",
                        _CONSECUTIVE_FAILURE_LIMIT,
                    )
                    stop_event.set()
                    # Drain queue until sentinel arrives so producers never deadlock.
                    while True:
                        try:
                            drained = work_queue.get(timeout=_QUEUE_POLL_SECONDS)
                            if drained is _SENTINEL:
                                break
                        except queue.Empty:
                            if not producer.is_alive():
                                break
                    break
        finally:
            stop_event.set()
            producer.join(timeout=10.0)

    stats.processed = len(processed)
    stats.wall_s = time.monotonic() - t_start
    logger.info(
        "Ingestion complete: partition=%s processed=%d newly_ingested=%d skipped_ledger=%d "
        "skipped_chroma=%d unparseable=%d failed=%d total_chunks=%d wall_s=%.2f",
        active_partition,
        stats.processed,
        stats.newly_ingested,
        stats.skipped_ledger,
        stats.skipped_chroma,
        stats.unparseable,
        stats.failed,
        stats.total_chunks,
        stats.wall_s,
    )
    return IngestionResult(processed_papers=processed, stats=stats)
