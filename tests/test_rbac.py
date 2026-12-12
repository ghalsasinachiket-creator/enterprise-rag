"""The access policy, checked exhaustively against every chunk in the corpus."""
import numpy as np
import pytest

from app.auth import Principal
from app.ingestion.pipeline import prepare_chunks
from app.rbac import access_filter, combine_filters, is_allowed
from app.retrieval.vectorstore import build_filter
from pathlib import Path

RAW = Path("data/raw")

PERSONAS = {
    "intern_hr_public": Principal("erin", "intern", ("hr",), "public"),
    "hr_internal": Principal("alice", "employee", ("hr",), "internal"),
    "finance_conf": Principal("bob", "manager", ("finance",), "confidential"),
    "eng_internal": Principal("carol", "engineer", ("engineering",), "internal"),
    "legal_conf": Principal("dave", "counsel", ("legal",), "confidential"),
    "exec_all": Principal("frank", "executive", ("*",), "confidential"),
    "multi_dept": Principal("gina", "analyst", ("hr", "legal"), "internal"),
    "no_departments": Principal("hal", "guest", (), "confidential"),
}


def test_is_allowed_examples():
    alice = PERSONAS["hr_internal"]
    assert is_allowed(alice, "finance", 0)          # public is visible everywhere
    assert is_allowed(alice, "hr", 1)               # own department, within clearance
    assert not is_allowed(alice, "hr", 2)           # own department, above clearance
    assert not is_allowed(alice, "finance", 1)      # other department, even though within clearance
    assert is_allowed(PERSONAS["exec_all"], "legal", 2)
    assert not is_allowed(PERSONAS["no_departments"], "hr", 1)


@pytest.mark.parametrize("name", PERSONAS)
def test_filter_returns_exactly_the_allowed_chunks(store, embedder, name):
    """Retrieve everything the filter lets through (limit above corpus size) and compare with the policy
    computed independently in Python over every chunk. They must match exactly: nothing extra (a leak)
    and nothing missing (over-blocking)."""
    p = PERSONAS[name]
    all_chunks = prepare_chunks(RAW)
    expected = {c.id for c in all_chunks if is_allowed(p, c.metadata["department"], c.metadata["tier_level"])}
    hits = store.search(np.ones(embedder.dim, dtype=np.float32), limit=len(all_chunks) + 50,
                        query_filter=access_filter(p))
    assert {h.id for h in hits} == expected


def test_user_filter_can_only_narrow(store, embedder):
    alice = PERSONAS["hr_internal"]
    flt = combine_filters(access_filter(alice), build_filter(departments=["finance"]))
    hits = store.search(embedder.embed_query("budget"), limit=500, query_filter=flt)
    assert hits and all(h.metadata["department"] == "finance" and h.metadata["tier_level"] == 0 for h in hits)


def test_combine_filters_handles_none():
    assert combine_filters(None, None) is None
    assert combine_filters(access_filter(PERSONAS["exec_all"]), None) is not None
