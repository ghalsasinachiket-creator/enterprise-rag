"""End-to-end ingestion: load -> chunk -> embed (in batches) -> upsert into Qdrant.

    python -m app.ingestion.pipeline --root data/raw --batch-size 64 --reset

Re-running is safe: each source file's old chunks are deleted first and chunk IDs are deterministic.
"""
import argparse
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from app.retrieval.vectorstore import DEFAULT_COLLECTION, QdrantStore

from .chunking import chunk_documents, recursive_chunk
from .embeddings import Embedder, make_embedder
from .loaders import load_corpus
from .models import Chunk

log = logging.getLogger(__name__)


@dataclass
class IngestStats:
    files: int
    chunks: int
    batch_size: int
    embed_seconds: float
    upsert_seconds: float

    @property
    def total_seconds(self) -> float:
        return self.embed_seconds + self.upsert_seconds

    @property
    def chunks_per_second(self) -> float:
        return self.chunks / self.total_seconds if self.total_seconds else 0.0

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(total_seconds=self.total_seconds, chunks_per_second=self.chunks_per_second)
        return d


def prepare_chunks(root: Path, splitter: Callable[[str], list[str]] = recursive_chunk) -> list[Chunk]:
    return chunk_documents(load_corpus(root), splitter)


def ingest_chunks(chunks: list[Chunk], store: QdrantStore, embedder: Embedder,
                  batch_size: int = 64, replace: bool = True) -> IngestStats:
    """Embed and upsert already-prepared chunks, timing the two stages separately."""
    sources = {c.metadata["source"] for c in chunks}
    if replace:
        store.delete_sources(sources)

    embed_s = upsert_s = 0.0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        t0 = time.perf_counter()
        vectors = embedder.embed_documents([c.text for c in batch])
        t1 = time.perf_counter()
        store.upsert(batch, vectors)
        t2 = time.perf_counter()
        embed_s += t1 - t0
        upsert_s += t2 - t1
    return IngestStats(files=len(sources), chunks=len(chunks), batch_size=batch_size,
                       embed_seconds=embed_s, upsert_seconds=upsert_s)


def ingest(root: Path, store: QdrantStore, embedder: Embedder,
           splitter: Callable[[str], list[str]] = recursive_chunk,
           batch_size: int = 64, reset: bool = False) -> IngestStats:
    store.ensure_collection(reset=reset)
    chunks = prepare_chunks(root, splitter)
    log.info("Prepared %d chunks from %s", len(chunks), root)
    return ingest_chunks(chunks, store, embedder, batch_size=batch_size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--embedder", default="bge", help="bge (default), hash, or a sentence-transformers model name")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=120)
    ap.add_argument("--reset", action="store_true", help="drop and recreate the collection first")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    embedder = make_embedder(args.embedder)
    store = QdrantStore(args.collection, dim=embedder.dim)
    stats = ingest(args.root, store, embedder,
                   splitter=lambda t: recursive_chunk(t, args.chunk_size, args.overlap),
                   batch_size=args.batch_size, reset=args.reset)
    print(f"Ingested {stats.chunks} chunks from {stats.files} files "
          f"(embed {stats.embed_seconds:.2f}s, upsert {stats.upsert_seconds:.2f}s, "
          f"{stats.chunks_per_second:.1f} chunks/s). Collection now holds {store.count()} points.")
    store.close()


if __name__ == "__main__":
    main()
