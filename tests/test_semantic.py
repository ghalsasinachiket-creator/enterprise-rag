import pytest

from app.ingestion.chunking import chunk_documents
from app.ingestion.embeddings import HashEmbedder
from app.ingestion.models import Document
from app.ingestion.semantic import SemanticChunker, split_sentences

TOPIC_A = ("Kubernetes cluster nodes run containers. The cluster scheduler places containers on nodes. "
           "Nodes report cluster health to the scheduler. Container restarts are handled by the cluster. ")
TOPIC_B = ("Parental leave covers newborn care. Employees apply for leave through the leave portal. "
           "Leave balances roll over each year. Managers approve leave requests within days. ")


@pytest.fixture
def chunker():
    return SemanticChunker(HashEmbedder(), max_chars=800, min_chars=150, percentile=80)


def test_sentence_splitting_handles_periods_and_newlines():
    assert split_sentences("One. Two!\nThree row | a=1\n\nFour?") == ["One.", "Two!", "Three row | a=1", "Four?"]


def test_short_text_stays_whole(chunker):
    assert chunker.split("A short note. Nothing else.") == ["A short note. Nothing else."]


def test_empty_text(chunker):
    assert chunker.split("   \n ") == []


def test_splits_at_topic_change(chunker):
    chunks = chunker.split(TOPIC_A * 2 + TOPIC_B * 2)
    assert len(chunks) >= 2
    first_b = next(i for i, c in enumerate(chunks) if "leave" in c.lower())
    assert all("kubernetes" not in c.lower() for c in chunks[first_b:])  # topics are not mixed after the shift


def test_respects_max_chars():
    ch = SemanticChunker(HashEmbedder(), max_chars=300, min_chars=100)
    chunks = ch.split((TOPIC_A + TOPIC_B) * 6)
    assert len(chunks) > 1 and all(len(c) <= 300 for c in chunks)


def test_no_text_is_lost(chunker):
    text = (TOPIC_A + TOPIC_B) * 3
    joined = " ".join(chunker.split(text))
    assert all(s in joined for s in split_sentences(text))


def test_oversized_sentence_is_hard_split():
    ch = SemanticChunker(HashEmbedder(), max_chars=200, min_chars=50)
    chunks = ch.split("Short intro here. " + "word " * 200 + ". Short outro here.")
    assert all(len(c) <= 200 for c in chunks)


def test_deterministic(chunker):
    text = (TOPIC_A + TOPIC_B) * 2
    assert chunker.split(text) == chunker.split(text)


def test_plugs_into_chunk_documents(chunker):
    doc = Document(text=TOPIC_A * 2 + TOPIC_B * 2, metadata={"source": "x/y/2025-01-01_a.pdf", "page_number": 3,
                                                           "department": "hr", "access_tier": "public"})
    chunks = chunk_documents([doc], chunker.split)
    assert len(chunks) >= 2
    assert all(c.metadata["page_number"] == 3 and c.metadata["department"] == "hr" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_min_must_be_below_max():
    with pytest.raises(ValueError):
        SemanticChunker(HashEmbedder(), max_chars=100, min_chars=100)
