import json
from pathlib import Path

import pytest

from app.ingestion.chunking import chunk_documents, chunk_id, recursive_chunk
from app.ingestion.loaders import load_corpus, load_file, path_metadata

RAW = Path("data/raw")
TRUTH = Path("data/ground_truth/canaries.json")
needs_data = pytest.mark.skipif(not (RAW.exists() and TRUTH.exists()),
                                reason="run `python data/generate_data.py --clean` first")


# ---- chunker unit tests ---------------------------------------------------- #
def test_short_text_is_one_chunk():
    assert recursive_chunk("Hello world.", size=100, overlap=10) == ["Hello world."]


def test_chunks_respect_size_and_cover_all_words():
    text = " ".join(f"Sentence number {i} ends here." for i in range(200))
    chunks = recursive_chunk(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    joined = " ".join(chunks)
    assert all(f"number {i} " in joined for i in range(200))  # nothing dropped


def test_sentences_are_not_split_when_they_fit():
    text = "First sentence is here. " * 30 + "The key fact is 412 crore INR. " + "Filler sentence. " * 30
    chunks = recursive_chunk(text, size=200, overlap=40)
    assert any("The key fact is 412 crore INR." in c for c in chunks)


def test_very_long_word_is_hard_split():
    chunks = recursive_chunk("x" * 2500, size=1000, overlap=100)
    assert all(len(c) <= 1000 for c in chunks) and len(chunks) >= 3


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        recursive_chunk("text", size=100, overlap=100)


def test_chunk_ids_are_deterministic_and_distinct():
    assert chunk_id("a.pdf", 1, 0) == chunk_id("a.pdf", 1, 0)
    assert chunk_id("a.pdf", 1, 0) != chunk_id("a.pdf", 1, 1)
    assert chunk_id("a.pdf", 1, 0) != chunk_id("a.pdf", 2, 0)


# ---- metadata -------------------------------------------------------------- #
def test_path_metadata(tmp_path):
    f = tmp_path / "finance" / "confidential" / "2025-03-09_budget.pdf"
    f.parent.mkdir(parents=True)
    f.touch()
    m = path_metadata(f, tmp_path)
    assert m["department"] == "finance" and m["access_tier"] == "confidential"
    assert m["tier_level"] == 2 and m["date"] == "2025-03-09" and m["date_int"] == 20250309


def test_bad_tier_is_rejected(tmp_path):
    f = tmp_path / "hr" / "secret" / "2025-01-01_x.pdf"
    f.parent.mkdir(parents=True)
    f.touch()
    with pytest.raises(ValueError):
        path_metadata(f, tmp_path)


# ---- end-to-end on the generated corpus ------------------------------------ #
@needs_data
def test_every_file_loads_and_every_document_has_metadata():
    docs = list(load_corpus(RAW))
    assert docs
    required = {"source", "department", "access_tier", "tier_level", "date", "date_int", "format", "page_number"}
    for d in docs:
        assert required <= d.metadata.keys()
        assert d.text.strip()


@needs_data
def test_pdf_footers_are_removed():
    for d in load_corpus(RAW):
        if d.metadata["format"] == "pdf":
            assert "| CONFIDENTIAL |" not in d.text and "| INTERNAL |" not in d.text
            assert "| PUBLIC |" not in d.text


@needs_data
def test_pdf_page_numbers_are_real():
    pdf = next(RAW.rglob("*.pdf"))
    pages = [d.metadata["page_number"] for d in load_file(pdf, RAW)]
    assert pages == list(range(1, len(pages) + 1))


@needs_data
def test_csv_and_markdown_have_no_page_number():
    for d in load_corpus(RAW):
        if d.metadata["format"] in ("csv", "md"):
            assert d.metadata["page_number"] is None


@needs_data
def test_ids_are_unique_across_corpus():
    chunks = chunk_documents(load_corpus(RAW))
    assert len({c.id for c in chunks}) == len(chunks)


@needs_data
def test_chunking_is_reproducible():
    a = [c.id for c in chunk_documents(load_corpus(RAW))]
    b = [c.id for c in chunk_documents(load_corpus(RAW))]
    assert a == b


@needs_data
@pytest.mark.parametrize("canary", json.loads(TRUTH.read_text()) if TRUTH.exists() else [], ids=lambda c: c["id"])
def test_canary_survives_ingestion_with_correct_metadata(canary):
    """The planted fact must land in a chunk carrying the right file, page, department and tier.
    If this passes, page-level citations and RBAC filters have correct data to work with."""
    chunks = chunk_documents(load_corpus(RAW))
    hits = [c for c in chunks if canary["expected_answer"] in c.text and c.metadata["source"] == canary["source"]]
    assert hits, "answer text not found in any chunk of its source file"
    assert any(
        c.metadata["page_number"] == canary["page"]
        and c.metadata["department"] == canary["department"]
        and c.metadata["access_tier"] == canary["access_tier"]
        and c.metadata["tier_level"] == canary["min_tier_level"]
        for c in hits)
