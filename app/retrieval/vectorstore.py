"""Qdrant wrapper.

Local mode (default): data lives in a folder (`QDRANT_PATH`, default ./qdrant_storage); no server or Docker.
Server mode: set `QDRANT_URL` (e.g. http://localhost:6333, or http://qdrant:6333 inside Docker Compose).
The rest of the code is identical in both modes.

The collection uses cosine distance. `build_filter` turns access-control and metadata constraints into a
Qdrant filter that is applied *inside* the vector search, so restricted chunks are never retrieved at all.
This same function is what the RBAC layer in the RAG service will call.
"""
import os
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from qdrant_client import QdrantClient, models

from app.ingestion.models import Chunk

DEFAULT_COLLECTION = "enterprise_docs"
KEYWORD_FIELDS = ["department", "access_tier", "source", "format"]
INTEGER_FIELDS = ["tier_level", "date_int"]


@dataclass
class Hit:
    id: str
    score: float  # cosine similarity (higher is better)
    text: str
    metadata: dict[str, Any]


def build_filter(
    departments: Sequence[str] | None = None,
    max_tier_level: int | None = None,
    date_from: int | None = None,
    date_to: int | None = None,
    sources: Sequence[str] | None = None,
) -> models.Filter | None:
    """All supplied constraints are ANDed. Dates are YYYYMMDD integers (e.g. 20250309)."""
    must: list[models.Condition] = []
    if departments is not None:
        must.append(models.FieldCondition(key="department", match=models.MatchAny(any=list(departments))))
    if max_tier_level is not None:
        must.append(models.FieldCondition(key="tier_level", range=models.Range(lte=max_tier_level)))
    if date_from is not None or date_to is not None:
        must.append(models.FieldCondition(key="date_int", range=models.Range(gte=date_from, lte=date_to)))
    if sources is not None:
        must.append(models.FieldCondition(key="source", match=models.MatchAny(any=list(sources))))
    return models.Filter(must=must) if must else None


class QdrantStore:
    def __init__(self, collection: str = DEFAULT_COLLECTION, dim: int = 384,
                 path: str | None = None, url: str | None = None):
        url = url or os.getenv("QDRANT_URL")
        self.is_local = not url
        if url:
            self.client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"))
        else:
            self.client = QdrantClient(path=path or os.getenv("QDRANT_PATH", "qdrant_storage"))
        self.collection = collection
        self.dim = dim

    # ---- collection management ------------------------------------------- #
    def ensure_collection(self, reset: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and reset:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE))
        if self.is_local:  # local mode has no index support (and warns if you ask); servers do
            return
        # Payload indexes keep filtered search fast on a server.
        for field in KEYWORD_FIELDS:
            self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)
        for field in INTEGER_FIELDS:
            self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.INTEGER)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    # ---- writes ---------------------------------------------------------- #
    def delete_sources(self, sources: Iterable[str]) -> None:
        """Remove every chunk of the given files, so a re-ingested file never leaves stale chunks behind."""
        sources = list(sources)
        if not sources:
            return
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=build_filter(sources=sources)))

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        points = [
            models.PointStruct(id=c.id, vector=v.tolist(), payload={"text": c.text, **c.metadata})
            for c, v in zip(chunks, vectors)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    # ---- reads ----------------------------------------------------------- #
    def search(self, vector: np.ndarray, limit: int = 10, query_filter: models.Filter | None = None) -> list[Hit]:
        res = self.client.query_points(
            self.collection, query=vector.tolist(), query_filter=query_filter,
            limit=limit, with_payload=True)
        hits = []
        for p in res.points:
            payload = dict(p.payload or {})
            hits.append(Hit(id=str(p.id), score=float(p.score), text=payload.pop("text", ""), metadata=payload))
        return hits

    def close(self) -> None:
        self.client.close()
