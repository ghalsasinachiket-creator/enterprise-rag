"""Quick look at what the loaders and chunker produce.

    python -m app.ingestion.preview data/raw
"""
import argparse
import logging
import statistics
from collections import Counter
from pathlib import Path

from .chunking import chunk_documents
from .loaders import load_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=Path("data/raw"))
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=120)
    ap.add_argument("--show", type=int, default=2, help="number of sample chunks to print")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    from .chunking import recursive_chunk
    docs = list(load_corpus(args.root))
    chunks = chunk_documents(docs, lambda t: recursive_chunk(t, args.size, args.overlap))

    print(f"Documents (pages/sections/row blocks): {len(docs)}")
    print(f"Chunks: {len(chunks)}")
    lengths = [c.metadata["char_count"] for c in chunks]
    print(f"Chunk length chars: min={min(lengths)} median={int(statistics.median(lengths))} max={max(lengths)}")
    print("By format:", dict(Counter(c.metadata["format"] for c in chunks)))
    print("By tier:  ", dict(Counter(c.metadata["access_tier"] for c in chunks)))
    print("By dept:  ", dict(Counter(c.metadata["department"] for c in chunks)))
    print("Unique IDs:", len({c.id for c in chunks}) == len(chunks))

    for c in chunks[:: max(1, len(chunks) // max(1, args.show))][: args.show]:
        m = c.metadata
        print("\n--- sample chunk ---")
        print({k: m[k] for k in ("source", "department", "access_tier", "date", "page_number", "chunk_index")})
        print(c.text)


if __name__ == "__main__":
    main()
