"""Compare the recursive and semantic chunkers.

    python -m benchmarks.chunker_comparison                  # real bge model
    python -m benchmarks.chunker_comparison --embedder hash  # plumbing check, no model download

For each chunker it reports: chunking time, number and size of chunks, embed+upsert time, and retrieval
quality on the planted canary facts (recall@k and MRR). A canary counts as found when a retrieved chunk comes
from the right file and page and contains the expected answer. Retrieval uses the RBAC-style tier filter,
so each question is asked with exactly the clearance its answer needs.

Results are written to benchmarks/results/chunker_comparison.csv.
"""
import argparse
import csv
import json
import statistics
import tempfile
import time
from pathlib import Path

from app.ingestion.chunking import recursive_chunk
from app.ingestion.embeddings import make_embedder
from app.ingestion.pipeline import ingest_chunks, prepare_chunks
from app.ingestion.semantic import SemanticChunker
from app.retrieval.vectorstore import QdrantStore, build_filter

RESULTS = Path("benchmarks/results")


def canary_quality(store: QdrantStore, embedder, canaries: list[dict], k: int) -> tuple[float, float]:
    """Return (recall@k, MRR) over the canary questions."""
    found, rr = 0, 0.0
    for c in canaries:
        flt = build_filter(max_tier_level=c["min_tier_level"])
        hits = store.search(embedder.embed_query(c["question"]), limit=k, query_filter=flt)
        for rank, h in enumerate(hits, start=1):
            if (h.metadata["source"] == c["source"] and h.metadata["page_number"] == c["page"]
                    and c["expected_answer"] in h.text):
                found += 1
                rr += 1.0 / rank
                break
    return found / len(canaries), rr / len(canaries)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--truth", type=Path, default=Path("data/ground_truth/canaries.json"))
    ap.add_argument("--embedder", default="bge")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--percentile", type=float, default=80.0, help="semantic breakpoint percentile")
    args = ap.parse_args()

    embedder = make_embedder(args.embedder)
    canaries = json.loads(args.truth.read_text())
    embedder.embed_documents(["warm-up"])

    variants = {
        "recursive": lambda text: recursive_chunk(text, 800, 120),
        "semantic": SemanticChunker(embedder, max_chars=800, min_chars=250, percentile=args.percentile).split,
    }

    rows = []
    for name, splitter in variants.items():
        t0 = time.perf_counter()
        chunks = prepare_chunks(args.root, splitter)
        chunk_s = time.perf_counter() - t0

        with tempfile.TemporaryDirectory() as tmp:
            store = QdrantStore("cmp", dim=embedder.dim, path=tmp)
            store.ensure_collection(reset=True)
            stats = ingest_chunks(chunks, store, embedder, batch_size=args.batch_size, replace=False)
            recall, mrr = canary_quality(store, embedder, canaries, args.k)
            store.close()

        sizes = [len(c.text) for c in chunks]
        row = {"chunker": name, "chunks": len(chunks),
               "median_chars": int(statistics.median(sizes)), "min_chars": min(sizes), "max_chars": max(sizes),
               "chunking_s": round(chunk_s, 2), "embed_s": round(stats.embed_seconds, 2),
               "upsert_s": round(stats.upsert_seconds, 2),
               "end_to_end_s": round(chunk_s + stats.total_seconds, 2),
               f"recall@{args.k}": round(recall, 3), "mrr": round(mrr, 3)}
        rows.append(row)

    header = list(rows[0])
    print(f"\n{len(canaries)} canary questions, embedder={args.embedder}\n")
    print("  ".join(f"{h:>13}" for h in header))
    for r in rows:
        print("  ".join(f"{str(r[h]):>13}" for h in header))

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "chunker_comparison.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
