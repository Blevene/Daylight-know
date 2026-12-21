# Why daily ingestion uses 32 GiB and takes hours

Review of Daylight-know at `49e1a5a`, 21 December 2026. The initial sample covers noon to 15:31 Eastern. A follow-up covers completion at 17:30 Eastern. This review combines a read-only code audit with process, index and log measurements.

**The strongest explanation for sustained memory use is the existing Chroma index.** The job opens a collection with about 14.9 million vector entries. A single anonymous memory region accounts for 25.3 GiB of the process's 31.2 GiB resident footprint. The footprint rose quickly and then stayed near 31–32 GiB for hours. This pattern is consistent with loading a large index. We have no allocator trace establishing ownership of the region or evidence of a steadily growing Python leak.

**For throughput, start by measuring the work done after chunking.** The first 129 stored papers generated 64,062 chunks. The application asks Chroma to embed and upsert every chunk. Papers already indexed but omitted from the digest can repeat that work on subsequent runs. Separate successful ingestion from digest history, then benchmark embedding reuse and chunk sizing.

## 1. Evidence from the running job

| Observation | Measurement | Interpretation |
|---|---:|---|
| Workstation RAM | 62 GiB, no swap | About 5 GiB was available during sampling. A separate build needed 23 GiB to start. |
| Process RSS | 31.2 GiB | Proportional set size was also 31.2 GiB. Almost all of it was private and anonymous. |
| Largest anonymous region | 25.3 GiB resident | About 81% of process RSS in one region. |
| HNSW index | 14,906,363 occupied slots, 16,777,216 capacity | Includes historical data. Slot count does not establish the number of unique papers or active vectors. |
| Level-zero index file | 23.27 GiB | Exact match for occupied slots multiplied by 1,676 bytes per record. |
| Chroma SQLite file | 37.32 GiB on disk | Storage footprint, measured separately from RAM. |
| Completed paper stores | 129 in approximately 3.5 hours | About 37 papers/hour across the job, or 497 chunks per paper. |
| Recent 5,000 stored documents | Mean 177 characters | 3,902 were under 256 characters and 1,801 under 80. The sample covers recent inserts only. |

The process already occupied about 31 GiB nine minutes after startup. ZFS also held about 16 GiB of cache in a separate workstation sample. That cache can shrink under pressure. Adding the database file sizes, page cache and anonymous RSS would double-count or conflate different resources.

### Follow-up after ingestion

The noon job finished storage at 17:17 Eastern. It reported **208 papers and 99,357 chunks** in 5 hours 17 minutes, averaging 39 papers/hour and 478 chunks per paper. Ranking selected 20 of 200 arXiv papers and all eight OpenAlex papers. That leaves 180 stored papers outside the final digest selection. These are potentially eligible for repeated ingestion if encountered again. This count does not establish how many will recur.

At 17:29, while generating summaries, process RSS was still about 30.3 GiB. The job completed at 17:30:47 with 28 papers in the digest. The waiting build cleared its 23 GiB memory check at 17:30:58. This timing supports the process-lifetime explanation but does not identify which allocator owned the large region.

A useful first memory experiment is to run ingestion in a short-lived child process and return only paper metadata to the digest process. Verify that later stages do not reopen the index and that database writes are durable on exit. This could release the index for the post-processing period while leaving peak ingestion memory unchanged.

### Why the index is the leading memory suspect

The entry point opens an embedded persistent Chroma client in [vectorstore.py](../src/digest_pipeline/vectorstore.py#L43-L46). The open HNSW header and file lengths were consistent with each other.

- The vector dimension is 384. At four bytes per component, the vector alone occupies 1,536 bytes.
- The level-zero file contained 14,906,363 × 1,676 = 24,983,064,388 bytes.
- At full allocated capacity, that stride corresponds to 26.19 GiB before upper graph levels, mappings and other working storage. Capacity is separate from physical residency.

A smaller worker pool may reduce transient allocations. It is unlikely to free most of the 25.3 GiB region if that region belongs to the shared index. Moving Chroma into another process on the same machine would improve observability but would still consume workstation RAM. For a meaningful reduction, benchmark an active index with a bounded size and a way to search historical partitions, or a service with separate memory resources. Verify historical search coverage and recall before migrating anything.

### Where elapsed time goes

The log records chunk production and successful storage. Among 121 stores with exactly one earlier matching chunk count, the median interval was approximately 259 seconds. Larger papers tended to spend longer in this interval. Concurrent workers overlap, so this per-paper interval can exceed the average wall time between completions.

| Chunks per paper | Matched observations | Median seconds from production to storage |
|---|---:|---:|
| 1–249 | 15 | 65.6 |
| 250–499 | 60 | 234.7 |
| 500–749 | 26 | 394.6 |
| 750–999 | 13 | 552.1 |

The table omits seven matches with at least 1,000 chunks. Chunk count is an imperfect join key. The production log lacks a paper identifier at that stage. These intervals combine embedding, contention, index updates and persistence. Timing each stage with a shared paper ID is the first step toward assigning costs.

## 2. Code findings and recommended changes

### Avoid indexing the same paper repeatedly

[The pipeline](../src/digest_pipeline/pipeline.py#L287-L404) fetches papers before filtering seen IDs, stores the remaining pool, selects digest papers and then replaces the processed list with that selection. Only the selected list reaches [the seen-paper ledger](../src/digest_pipeline/seen_papers.py). A successful store followed by a ranking exclusion or interruption can therefore lead to another extraction, embedding and upsert. [Stable chunk IDs](../src/digest_pipeline/vectorstore.py#L77-L82) allow replacement but do not save computation.

Keep digest history and ingestion history independent. Record successful writes immediately using canonical paper ID, revision or content fingerprint, chunker configuration and embedding model version. Check that record before expensive work where possible. Preserve eligibility for future digest selection and the existing full-pool archive behavior. If a revision produces fewer chunks, reconcile obsolete chunk IDs after the replacement succeeds.

### Measure embedding initialization and concurrency

[Storage](../src/digest_pipeline/vectorstore.py#L43-L110) passes documents to Chroma without explicit embeddings. In the installed ChromaDB 1.5.1 default path, `DefaultEmbeddingFunction.__call__` creates an `ONNXMiniLM_L6_V2` instance. Its inference session is cached per instance. A shared collection can therefore recreate sessions across calls. The persisted schema indicated a default embedder in a preliminary read. Confirm the live embedder and count actual session creations before assigning a speedup to reuse.

[The default worker count is four](../src/digest_pipeline/config.py#L72), and [each ingestion worker](../src/digest_pipeline/pipeline.py#L130-L195) performs extraction, chunking, embedding and writing. Multiple ONNX thread pools can compete for CPU. The earlier eight-worker download pool completes before this stage. The actual ingestion setting was not independently verified.

Compare the current path against one warmed MiniLM session feeding a bounded write queue. Pass embeddings explicitly and preserve tokenizer, pooling, normalization, dimensions and query-side compatibility. Measure one, two and four extraction workers independently of the number of inference sessions. Record session setup time, embedding time and upsert time separately.

### Check whether segmentation creates unnecessary vectors

[The semantic chunker](../src/digest_pipeline/chunker.py#L21-L43) caches a Model2Vec model and uses a similarity threshold of 0.8 and a 2,048-token ceiling. It creates segment boundaries. Retrieval embeddings serve a separate purpose. The installed Chroma MiniLM implementation pads or truncates inputs to 256 tokens. A ceiling of 2,048 permits both very small spans and spans too large for the retrieval encoder.

Measure lengths using the retrieval tokenizer. The character counts above do not establish token counts. Compare current segmentation with merging adjacent short spans within section boundaries and splitting oversized spans. Measure vector count, time, truncation, retrieval recall and citation quality. A segmentation change requires versioning and a migration plan for existing IDs.

### Release PDF resources before embedding

[Extraction](../src/digest_pipeline/extractor.py#L27-L44) creates a reader, holds extracted page text and makes additional joined and encoding copies. The installed pypdf reader caches pages and resolved objects. Pages can refer back to the reader. Use a context manager to release those resources before chunking. Test large PDFs and failures separately. Bound outstanding futures so unexpected exceptions cannot retain many worker tracebacks at once. Successful futures return lightweight paper metadata.

## 3. Validation plan

Run each comparison in a fresh process with generated PDFs, offline cached models, disabled external delivery and a temporary database. **Do not rely on the CLI dry-run flag for isolation.** [The CLI](../src/digest_pipeline/pipeline.py#L429-L436) still calls the pipeline, which enters persistent ingestion and ledger paths.

| Order | Controlled comparison | What to measure |
|---|---|---|
| 1 | Precomputed 384-dimensional vectors in successively larger temporary indexes | RSS before opening, after first write and after idle. Fit resident bytes per indexed vector. |
| 2 | Current default embedder versus a persistent instance on identical chunks | Session creation count, CPU time, wall time, threads, peak RSS and vector agreement. |
| 3 | One, two and four workers with fixed embedding concurrency | Papers/hour, chunks/second, queue depth and p50/p95 latency per stage. |
| 4 | Two overlapping runs, an interruption and a revised paper | Repeated embedding count, checkpoint correctness, stale IDs and digest eligibility. |
| 5 | Existing segmentation versus bounded adjacent-span merging | Index growth, retrieval-token distribution, recall and citation quality. |
| 6 | Repeated PDF extraction with and without explicit reader cleanup | Peak and post-batch private RSS, Python heap and failure behavior. |

Use process RSS and proportional set size alongside Python heap tracing. Native Chroma and ONNX allocations may be invisible to Python-only profiling. Compare identical inputs with fixed versions, preserve per-stage timings and report cold-start separately from steady-state throughput.

## 4. Scope and limitations

The scheduled Python 3.10 launcher resolved to the editable checkout. The review covered the application, installed ChromaDB 1.5.1 and ONNX Runtime 1.23.2 paths, process memory maps, open file sizes, HNSW header metadata, aggregate document lengths and the job log. It did not run another ingestion job, change data, stop the live process or change its schedule.

An exploratory SQLite read using immutable mode during concurrent writes returned a malformed-page error. The same length query succeeded under normal read-only locking. A later metadata query encountered a busy database. These observations do not establish corruption. Use a consistent offline snapshot for further database analysis. Avoid immutable mode against a live writer.
