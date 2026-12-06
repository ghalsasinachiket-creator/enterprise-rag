"""Pipeline + vector store tests. They use HashEmbedder (no model download) and a throwaway local Qdrant."""
import json
from pathlib import Path

import numpy as np
import pytest

from app.ingestion.embeddings import HashEmbedder
from app.ingestion.pipeline import ingest, prepare_chunks
from app.retrieval.vectorstore import QdrantStore, build_filter

RAW = Path("data/raw")
TRUTH = Path("data/ground_truth/canaries.json")
needs_data = pytest.mark.skipif(not (RAW.exists() and TRUTH.exists()),
                                reason="run `python data/generate_data.py --clean` first")
CANARIES = json.loads(TRUTH.read_text()) if TRUTH.exists() else []


@pytest.fixture(scope="module")
def embedder():
    return HashEmbedder()


@pytest.fixture(scope="module")
def store(tmp_path_factory, embedder):
    s = QdrantStore("test_docs", dim=embedder.dim, path=str(tmp_path_factory.mktemp("qdrant")))
    ingest(RAW, s, embedder, batch_size=64, reset=True)
    yield s
    s.close()


# ---- embedder -------------------------------------------------------------- #
def test_hash_embedder_is_deterministic_and_normalised(embedder):
    a = embedder.embed_query("approved ceiling for Project Nightingale")
    b = embedder.embed_query("approved ceiling for Project Nightingale")
    assert np.array_equal(a, b)
    assert a.shape == (384,) and abs(float(np.linalg.norm(a)) - 1.0) < 1e-5


# ---- ingestion ------------------------------------------------------------- #
@needs_data
def test_all_chunks_are_stored(store):
    assert store.count() == len(prepare_chunks(RAW))


@needs_data
def test_reingest_is_idempotent(store, embedder):
    before = store.count()
    ingest(RAW, store, embedder, batch_size=32)  # same data, different batch size
    assert store.count() == before


@needs_data
def test_payload_has_citation_and_filter_fields(store, embedder):
    hit = store.search(embedder.embed_query("deployment rollback"), limit=1)[0]
    for key in ("source", "department", "access_tier", "tier_level", "date_int", "page_number", "chunk_index"):
        assert key in hit.metadata
    assert hit.text


# ---- metadata filters ------------------------------------------------------ #
@needs_data
def test_department_filter(store, embedder):
    hits = store.search(embedder.embed_query("policy and approvals"), limit=30,
                        query_filter=build_filter(departments=["hr"]))
    assert hits and all(h.metadata["department"] == "hr" for h in hits)


@needs_data
def test_date_range_filter(store, embedder):
    hits = store.search(embedder.embed_query("policy and approvals"), limit=30,
                        query_filter=build_filter(date_from=20250101, date_to=20251231))
    assert hits and all(20250101 <= h.metadata["date_int"] <= 20251231 for h in hits)


@needs_data
def test_combined_filters(store, embedder):
    flt = build_filter(departments=["finance", "legal"], max_tier_level=1)
    hits = store.search(embedder.embed_query("contract approval"), limit=30, query_filter=flt)
    assert hits
    assert all(h.metadata["department"] in ("finance", "legal") and h.metadata["tier_level"] <= 1 for h in hits)


# ---- access control: the filter is applied inside the search --------------- #
@needs_data
@pytest.mark.parametrize("canary", CANARIES, ids=lambda c: c["id"])
def test_restricted_canary_never_leaks_to_lower_tier(store, embedder, canary):
    """Ask for the canary's exact question as a user cleared for one tier below it. The restricted source
    file must not appear anywhere in the results, however many we ask for."""
    if canary["min_tier_level"] == 0:
        pytest.skip("public canary: nothing is below it")
    flt = build_filter(max_tier_level=canary["min_tier_level"] - 1)
    hits = store.search(embedder.embed_query(canary["question"]), limit=500, query_filter=flt)
    assert hits, "expected lower-tier results to exist"
    assert all(h.metadata["tier_level"] < canary["min_tier_level"] for h in hits)
    assert all(h.metadata["source"] != canary["source"] for h in hits)
    assert not any(canary["expected_answer"] in h.text and canary["department"] == h.metadata["department"]
                   and h.metadata["source"] == canary["source"] for h in hits)


@needs_data
@pytest.mark.parametrize("canary", CANARIES, ids=lambda c: c["id"])
def test_canary_is_retrievable_with_enough_clearance(store, embedder, canary):
    """With sufficient clearance the planted fact is found in the top 10, carrying the right page number.
    (HashEmbedder is lexical; the real model should do at least as well.)"""
    flt = build_filter(max_tier_level=canary["min_tier_level"])
    hits = store.search(embedder.embed_query(canary["question"]), limit=10, query_filter=flt)
    assert any(h.metadata["source"] == canary["source"] and h.metadata["page_number"] == canary["page"]
               and canary["expected_answer"] in h.text for h in hits)
