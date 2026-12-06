"""Search the collection from the command line, with metadata filters.

    python -m app.retrieval.query_cli "approved ceiling for Project Nightingale"
    python -m app.retrieval.query_cli "approved ceiling for Project Nightingale" --max-tier 1
    python -m app.retrieval.query_cli "leave policy" --department hr --from-date 20240101
"""
import argparse

from app.ingestion.embeddings import make_embedder

from .vectorstore import DEFAULT_COLLECTION, QdrantStore, build_filter

TIER_LEVELS = {"public": 0, "internal": 1, "confidential": 2}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--embedder", default="bge")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--department", action="append", help="repeat to allow several departments")
    ap.add_argument("--max-tier", type=int, choices=[0, 1, 2], help="0 public, 1 internal, 2 confidential")
    ap.add_argument("--from-date", type=int, help="YYYYMMDD")
    ap.add_argument("--to-date", type=int, help="YYYYMMDD")
    args = ap.parse_args()

    embedder = make_embedder(args.embedder)
    store = QdrantStore(args.collection, dim=embedder.dim)
    flt = build_filter(args.department, args.max_tier, args.from_date, args.to_date)
    hits = store.search(embedder.embed_query(args.query), limit=args.top_k, query_filter=flt)
    if not hits:
        print("No results (nothing matched the filters).")
    for i, h in enumerate(hits, 1):
        m = h.metadata
        page = f" p.{m['page_number']}" if m.get("page_number") else ""
        print(f"\n#{i}  score={h.score:.3f}  {m['source']}{page}  [{m['department']}/{m['access_tier']}]")
        print("   " + h.text.replace("\n", " ")[:300])
    store.close()


if __name__ == "__main__":
    main()
