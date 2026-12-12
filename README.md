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
| 2 | Multi-tenant RAG with RBAC, re-ranking, page citations | Done |
| 4 | Dockerized FastAPI service, Prometheus metrics, client integration guide | Planned |

## Quick start

Requires Python 3.11+. CPU only; no GPU needed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers qdrant-client pymupdf pandas numpy reportlab matplotlib pytest

python data/generate_data.py --clean        # synthetic PDFs, CSVs, markdown + ground truth
python -m pytest -q                         # <your number> passed, 4 skipped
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

Run with `python -m pytest -q` (<your number> passed, 4 skipped; the skips are public-tier canaries, which have no lower tier to leak to).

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

## Task 2: secure multi-tenant RAG service

A FastAPI service that answers questions from the indexed documents, shows each user only what their role allows,
and returns answers with page citations that are verified in code rather than trusted.

```mermaid
flowchart LR
  U["Client + JWT"] --> A["FastAPI<br/>verify token: role, departments, clearance"]
  A --> R["Rewrite query<br/>(LLM, best effort)"]
  R --> S[("Qdrant search<br/>access filter inside the query")]
  S --> X["Cross-encoder re-rank"]
  X --> G{"Relevance gate"}
  G -- "no chunk above threshold" --> AB["Abstain<br/>(answer model not called)"]
  G -- "relevant chunks" --> L["Answer (LLM, JSON)"]
  L --> V{"Guardrails<br/>verbatim quotes, numbers, sources"}
  V -- "fails" --> AB
  V -- "passes" --> OUT["Answer + file / page citations"]
```

### Access control

Roles and clearance come from a signed JWT (`departments`, `clearance`). The policy is applied as a metadata
filter **inside the vector search**, so restricted chunks are never retrieved, re-ranked, or shown to the LLM.
Nothing relies on prompt instructions such as "do not reveal X".

| Chunk tier | Who can see it |
|---|---|
| public | every authenticated user, in every department |
| internal / confidential | users whose departments include the chunk's department (or `*`) **and** whose clearance is at or above the chunk's tier |

- Department, date and other filters supplied by the caller are ANDed on top of the access filter, so they can only narrow results.
- Every result is re-checked against the same policy in plain Python before it leaves the retriever (defence in depth).
- A refusal never reveals that a restricted document exists: the response is the same "not found" message as for any other unanswerable question.

Demo users (password is `<name>-demo-pass`; in production this is an identity provider):

| User | Departments | Clearance |
|---|---|---|
| alice | hr | internal |
| bob | finance | confidential |
| carol | engineering | internal |
| dave | legal | confidential |
| erin | hr | public |
| frank | all | confidential |

### Answer guardrails

1. **Relevance gate:** if no re-ranked chunk scores above `MIN_RERANK_SCORE`, the service abstains and the answer model is never called.
2. **Constrained generation:** the model receives only permitted chunks, fenced as untrusted data, and must reply in JSON with `[S#]` markers and a verbatim quote per cited source.
3. **Verification in code.** An answer is returned only if:
   - the JSON is valid (one retry is allowed);
   - every cited source is one that was actually supplied;
   - at least one quote appears word for word in its cited chunk;
   - every number in the answer appears in the cited chunks or in the question.
4. Otherwise the response is an abstention with a reason code: `no_results`, `low_relevance`, `model_abstained`,
   `bad_model_output`, `invalid_citation`, `no_valid_citations` or `unsupported_numbers`.
5. **Query rewriting** (resolves follow-ups such as "and what is the target called?") is best effort. If the model call fails, the original question is used. Rewriting affects retrieval quality only, never access.

### API

| Endpoint | Purpose |
|---|---|
| `POST /auth/token` | exchange credentials for a JWT |
| `GET /me` | the identity and clearance the token carries |
| `POST /search` | access-filtered retrieval and re-ranking, no LLM |
| `POST /query` | full RAG answer with citations (`"debug": true` also returns retrieved chunks and scores) |
| `GET /health` | liveness |

Interactive docs are served at `/docs`. Setup and run:

```bash
cp .env.example .env            # then set JWT_SECRET and GEMINI_API_KEY
python -m scripts.check_gemini  # verifies the key and model
python -m scripts.calibrate_threshold   # prints a MIN_RERANK_SCORE suggestion for your corpus and models
uvicorn app.main:app --port 8000
```

| Variable | Meaning |
|---|---|
| `JWT_SECRET` | required, at least 32 characters |
| `GEMINI_API_KEY`, `LLM_MODEL` | answer model |
| `REWRITE_MODEL` | optional lighter model for query rewriting |
| `MIN_RERANK_SCORE` | relevance gate; 0 disables it |
| `QDRANT_URL` | use a Qdrant server instead of the embedded store |

### Example (real output)

The same question asked by two users:

```text
bob   (finance, confidential): status=answered
      "Project Nightingale has an approved ceiling of 412 crore INR [S1]."
      citation: finance/confidential/2025-03-09_budget-forecast-and-acquisition-planning.pdf, p.3
alice (hr, internal):           status=abstained, reason=low_relevance
      "I couldn't find this in the documents you have access to."
      retrieved: HR and public documents only
```

A follow-up with history ("and what is the planned acquisition target called?") was rewritten to
"Project Nightingale planned acquisition target name" and answered correctly with the same page citation.

The cross-encoder returns raw scores, not probabilities. On this corpus the relevant chunk scored about +4 to +7 and
irrelevant chunks about -10 to -11. `scripts/calibrate_threshold.py` measures both groups and suggests a threshold
(0.88 here, which kept all 12 answerable test questions and rejected all 10 unanswerable ones). Re-run it whenever
the corpus, embedder or re-ranker changes. A typical answered query used 2 LLM calls, about 500 prompt tokens and 100 completion tokens.

### Tests

`python -m pytest -q` runs 269 tests (4 skipped) without any network access, using fake models:

- **Auth:** expired, tampered, wrong-secret, wrong-issuer, unsigned (`alg: none`) and wrong-algorithm tokens, malformed claims, and uniform login failures.
- **Policy:** for 8 personas, the filter returns exactly the chunks the policy allows (nothing extra, nothing missing).
- **HTTP-level leak tests:** 6 users each ask for the 12 planted facts; a fact may appear only if the policy allows it. Extra fields such as `clearance` in a request body have no effect.
- **LLM isolation:** every prompt sent to the (scripted) model is captured; text the caller may not see never appears in any prompt or response.
- **Guardrails:** fabricated quotes, invented numbers, wrong source ids, invalid JSON, model outages, and chunk text that tries to close the prompt's delimiter tags.

### Known limitations

- Demo users live in code and tokens are signed with a shared secret (HS256). Token revocation, refresh tokens and login rate limiting are not implemented.
- A verbatim quote proves the cited sentence exists in the chunk, not that it supports the claim. The number check is deliberately strict and also rejects derived values such as unit conversions.
- Free-tier Gemini models can return transient overload errors. Retries with backoff are built in, and rewriting falls back to the original question.
- Embedded Qdrant locks its folder, so the ingestion CLI cannot run while the API is up. The Docker setup in Task 4 uses a Qdrant server.
- The corpus is synthetic, so separation between relevant and irrelevant scores is cleaner than on real documents.

## Project layout

```
app/main.py          FastAPI service (auth, /search, /query)
app/auth.py          JWT creation and strict verification
app/rbac.py          access policy as a Qdrant filter, plus a plain-Python check
app/users.py         demo user directory (salted PBKDF2 hashes)
app/llm.py           Gemini client with retry and backoff
app/generation/      query rewriting, prompts, guardrails, RAG pipeline
app/ingestion/       loaders, chunking, semantic chunker, embeddings, ingestion pipeline
app/retrieval/       Qdrant store, filter builder, cross-encoder re-ranker, retriever, query CLI
scripts/             check_gemini.py, calibrate_threshold.py
benchmarks/          batch-size and chunker benchmarks (results/ holds CSVs and charts)
data/                synthetic data generator (raw/ and ground_truth/ are generated)
tests/               auth, access-policy, API, guardrail, pipeline and ingestion tests
```

## Roadmap

- Task 4: Docker Compose stack (API, Qdrant, Prometheus), health and metrics endpoints, load tests, and a client integration guide.
