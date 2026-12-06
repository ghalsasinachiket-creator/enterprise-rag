"""Batch-size benchmark for the ingestion pipeline.

    python -m benchmarks.ingest_benchmark                       # real bge model, CPU
    python -m benchmarks.ingest_benchmark --repeat 10           # scale the corpus up for steadier numbers
    python -m benchmarks.ingest_benchmark --embedder hash       # plumbing only, no model download

For each batch size it builds a fresh local Qdrant collection, ingests the same chunks, and records time
spent embedding vs. upserting. Results go to benchmarks/results/ingest_benchmark.csv and .png.
"""
import argparse
import csv
import platform
import tempfile
import uuid
from pathlib import Path

from app.ingestion.chunking import ID_NAMESPACE
from app.ingestion.embeddings import make_embedder
from app.ingestion.models import Chunk
from app.ingestion.pipeline import ingest_chunks, prepare_chunks
from app.retrieval.vectorstore import QdrantStore

RESULTS = Path("benchmarks/results")


def replicate(chunks: list[Chunk], times: int) -> list[Chunk]:
    """Make the corpus `times` bigger by cloning chunks under new deterministic IDs."""
    if times <= 1:
        return chunks
    out = list(chunks)
    for r in range(1, times):
        for c in chunks:
            out.append(Chunk(id=str(uuid.uuid5(ID_NAMESPACE, f"{c.id}|copy{r}")), text=c.text,
                             metadata={**c.metadata, "source": f"{c.metadata['source']}#copy{r}"}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--embedder", default="bge")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 64, 256, 1000])
    ap.add_argument("--repeat", type=int, default=1, help="clone the corpus this many times")
    args = ap.parse_args()

    embedder = make_embedder(args.embedder)
    chunks = replicate(prepare_chunks(args.root), args.repeat)
    print(f"Benchmarking {len(chunks)} chunks, embedder={args.embedder}, dim={embedder.dim}, "
          f"cpu={platform.processor() or platform.machine()}")
    embedder.embed_documents([c.text for c in chunks[:16]])  # warm-up: first call pays one-off load costs

    rows = []
    for bs in args.batch_sizes:
        with tempfile.TemporaryDirectory() as tmp:
            store = QdrantStore("bench", dim=embedder.dim, path=tmp)
            store.ensure_collection(reset=True)
            stats = ingest_chunks(chunks, store, embedder, batch_size=bs, replace=False)
            assert store.count() == len(chunks)
            store.close()
        row = {"batch_size": bs, "chunks": stats.chunks, "embed_s": round(stats.embed_seconds, 3),
               "upsert_s": round(stats.upsert_seconds, 3), "total_s": round(stats.total_seconds, 3),
               "chunks_per_s": round(stats.chunks_per_second, 1)}
        rows.append(row)
        print(f"  batch={bs:>5}  embed={row['embed_s']:>7}s  upsert={row['upsert_s']:>7}s  "
              f"total={row['total_s']:>7}s  {row['chunks_per_s']:>8} chunks/s")

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "ingest_benchmark.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipped the chart (pip install matplotlib)")
        return
    labels = [str(r["batch_size"]) for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.bar(labels, [r["embed_s"] for r in rows], label="embedding")
    ax1.bar(labels, [r["upsert_s"] for r in rows], bottom=[r["embed_s"] for r in rows], label="upsert")
    ax1.set(xlabel="batch size", ylabel="seconds", title="Time spent per stage")
    ax1.legend()
    ax2.plot(labels, [r["chunks_per_s"] for r in rows], marker="o")
    ax2.set(xlabel="batch size", ylabel="chunks / second", title="Throughput")
    fig.suptitle(f"Ingestion benchmark: {len(chunks)} chunks, {args.embedder} embedder, CPU")
    fig.tight_layout()
    fig.savefig(RESULTS / "ingest_benchmark.png", dpi=150)
    print(f"Wrote {RESULTS / 'ingest_benchmark.csv'} and {RESULTS / 'ingest_benchmark.png'}")


if __name__ == "__main__":
    main()
