"""Shared fixtures: a temporary Qdrant collection built from the generated corpus, with fast fake models."""
from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion.embeddings import HashEmbedder
from app.ingestion.pipeline import ingest
from app.retrieval.reranker import LexicalReranker
from app.retrieval.service import Retriever
from app.retrieval.vectorstore import QdrantStore

RAW = Path("data/raw")


@pytest.fixture(scope="session")
def settings():
    return Settings(_env_file=None, jwt_secret="test-secret-" + "x" * 32)


@pytest.fixture(scope="session")
def embedder():
    return HashEmbedder()


@pytest.fixture(scope="session")
def store(tmp_path_factory, embedder):
    s = QdrantStore("rbac_test", dim=embedder.dim, path=str(tmp_path_factory.mktemp("qdrant_rbac")))
    ingest(RAW, s, embedder, batch_size=64, reset=True)
    yield s
    s.close()


@pytest.fixture(scope="session")
def retriever(store, embedder):
    return Retriever(store, embedder, LexicalReranker(), candidates=25, top_k=5)
