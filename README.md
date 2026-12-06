# Enterprise RAG: secure document ingestion, retrieval and access control

A forward-deployed-engineering style project built for the Datheon FDE internship. It ingests messy,
multi-format client documents, indexes them in a vector database with access-control metadata, and
(in progress) serves them through a role-based, citation-checked RAG service packaged for client deployment.

The demo corpus is synthetic: a fictional company (Halcyon Systems) with four departments
(HR, Finance, Engineering, Legal) and three access tiers (public, internal, confidential).

## Status

| Task | Description | Status |
|---|---|---|
| 1 | Legacy data ingestion and vector ETL pipeline | Done |
| 2 | Multi-tenant RAG with RBAC, re-ranking, page citations | In progress |
| 4 | Dockerized FastAPI service, Prometheus metrics, client integration guide | Planned |

## Quick start

Requires Python 3.11+. CPU only; no GPU needed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers qdrant-client pymupdf pandas numpy reportlab matplotlib pytest

python data/generate_data.py --clean        # synthetic PDFs, CSVs, markdown + ground truth
python -m pytest -q                         # 63 passed, 4 skipped
python -m app.ingestion.pipeline --reset    # ingest into a local Qdrant (first run downloads ~130 MB model)

python -m app.retrieval.query_cli "approved ceiling for Project Nightingale"
python -m app.retrieval.query_cli "approved ceiling for Project Nightingale" --max-tier 1
```

The second query must not return the confidential finance document: the access filter is applied inside
the vector search, not after it.

## Task 1: vector ETL pipeline

```mermaid
flowchart LR
  A["PDF / CSV / Markdown<br/>data/raw/dept/tier/date_file"] --> B["Loaders<br/>per-page text + metadata"]
  B --> C["Chunker<br/>recursive or semantic"]
  C --> D["Embedder<br/>bge-small-en-v1.5, 384-d"]
  D --> E[("Qdrant<br/>cosine index")]
  E --> F["Filtered search<br/>department / tier / date"]
```

### How it works

- **Loaders** (`app/ingestion/loaders.py`)
  - PDFs are read page by page with PyMuPDF, so every chunk knows its page number (needed for citations).
    Repeated headers and footers are detected and removed so they do not pollute embeddings.
  - CSVs are grouped into blocks of 25 rows, each row rendered as `column=value` pairs.
  - Markdown is split by heading, with front matter removed.
- **Metadata on every chunk:** `source`, `department`, `access_tier`, `tier_level` (0 public, 1 internal,
  2 confidential), `date`, `date_int` (YYYYMMDD, for range filters), `format`, `page_number`, `chunk_index`.
  Department, tier and date come from the folder path and filename, the way client dumps usually arrive.
- **Chunking** (`chunking.py`, `semantic.py`): a recursive baseline (800 characters, 120 overlap, splitting at
  paragraph and sentence boundaries first) and an embedding-based semantic chunker.
- **Idempotent ingestion:** chunk IDs are deterministic UUIDs derived from file, page and position, and each
  file's old chunks are deleted before it is re-ingested, so re-running never duplicates or leaves stale data.
- **Vector store** (`app/retrieval/vectorstore.py`): Qdrant with cosine distance. It runs embedded in local mode
  by default and switches to a server by setting `QDRANT_URL`, with no code changes.
- **Metadata filtering:** `build_filter(departments, max_tier_level, date_from, date_to)` produces a Qdrant
  filter that is applied during search. This is the building block for the RBAC layer in Task 2.

### Ground truth and tests

`data/generate_data.py` plants 12 known facts ("canaries"), one per tier in each department, and records each
one's file, page number and minimum clearance in `data/ground_truth/canaries.json`. The tests use them to check that:

- every planted fact survives ingestion with the correct page number, department and tier;
- a user with lower clearance never receives a restricted chunk, even when asking for 500 results;
- a user with sufficient clearance retrieves the fact, with the correct page, in the top 10.

Run with `python -m pytest -q` (63 passed, 4 skipped; the skips are public-tier canaries, which have no lower tier to leak to).

### Benchmark 1: batch size

2,405 chunks (the corpus replicated 5x), bge-small-en-v1.5, CPU only, local-mode Qdrant.
Reproduce with `python -m benchmarks.ingest_benchmark --repeat 5`.

| Batch size | Embed (s) | Upsert (s) | Total (s) | Chunks/s |
|---|---|---|---|---|
| 16 | 42.5 | 68.7 | 111.2 | 21.6 |
| 64 | 45.7 | 37.8 | 83.5 | 28.8 |
| 256 | 46.2 | 37.6 | 83.8 | 28.7 |
| 1000 | 47.4 | 36.1 | 83.5 | 28.8 |

![Ingestion benchmark](benchmarks/results/ingest_benchmark.png)

- Embedding time is flat across batch sizes (about 45 s): on CPU the model, not batching, is the limit.
- Batch size 16 is clearly slower because upsert pays a fixed cost per call.
- Throughput plateaus from batch size 64, which is the default.
- Local-mode Qdrant runs in Python, so upsert is a large share of the time. This should be re-measured
  against a Qdrant server in Docker (Task 4).

### Benchmark 2: recursive vs. semantic chunking

481 to 486 chunks from the 33-file corpus. Reproduce with `python -m benchmarks.chunker_comparison`.
Quality is measured on the 12 canary questions, each asked with exactly the clearance its answer needs.
A hit means the right file, the right page and the expected answer text in the top 5.

| | Recursive | Semantic |
|---|---|---|
| Chunks | 481 | 486 |
| Median chunk size (chars) | 441 | 438 |
| Chunking time | 0.1 s | 9.1 s |
| End-to-end time | 18.8 s | 29.5 s |
| Recall@5 | 1.00 (12/12) | 0.92 (11/12) |
| MRR | 0.958 | 0.861 |

Semantic chunking cost about 57% more end to end (every sentence has to be embedded to find topic
boundaries) and did not improve retrieval on this corpus. The documents are generated from sentence templates
and have little real topic structure, and 12 questions is a small sample, so this means "no measurable benefit
here", not "semantic is worse". The default is therefore the recursive chunker; the semantic chunker is
available for corpora with long, loosely structured documents.

### Known limitations

- The corpus is synthetic and small; absolute numbers are indicative, not production figures.
- Scanned PDFs are not supported (no OCR); pages with no extractable text are skipped with a warning.
- CSV rows embed poorly as text. They appear as low-score filler matches, so a production system would query
  tabular data with SQL instead.
- Benchmarks ran on a laptop CPU with embedded Qdrant. Server-mode numbers will differ.

## Project layout

```
app/ingestion/    loaders, chunking, semantic chunker, embeddings, pipeline
app/retrieval/    Qdrant store and filter builder, query CLI
benchmarks/       batch-size and chunker benchmarks (results/ holds CSVs and charts)
data/             synthetic data generator (raw/ and ground_truth/ are generated)
tests/            ingestion, pipeline, RBAC leak and semantic chunker tests
```

## Roadmap

- Task 2: FastAPI service with JWT roles, query rewriting, cross-encoder re-ranking, answers that cite
  file and page, and abstention when nothing relevant is found.
- Task 4: Docker Compose stack (API, Qdrant, Prometheus), health and metrics endpoints, load tests, and a client integration guide.
