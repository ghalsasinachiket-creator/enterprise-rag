"""Re-ranking: re-score the vector-search candidates against the query with a cross-encoder.

A bi-encoder (the embedder) compares two independently computed vectors, which is fast but approximate.
A cross-encoder reads the query and one passage together, which is slower but much more accurate, so we
use it only on the ~25 candidates the vector search returned. Its score is also what the answer guardrail
uses later to decide whether anything relevant was actually found.
"""
import re
from dataclasses import dataclass
from typing import Protocol, Sequence

from .vectorstore import Hit

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class RankedHit:
    hit: Hit
    score: float  # reranker score; meaning depends on the reranker (higher is more relevant)


class Reranker(Protocol):
    def rerank(self, query: str, hits: Sequence[Hit], top_k: int) -> list[RankedHit]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER, device: str = "cpu"):
        from sentence_transformers import CrossEncoder  # lazy: heavy import

        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, hits: Sequence[Hit], top_k: int) -> list[RankedHit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.text) for h in hits], show_progress_bar=False)
        ranked = sorted(zip(hits, scores), key=lambda pair: float(pair[1]), reverse=True)
        return [RankedHit(h, float(s)) for h, s in ranked[:top_k]]


class NoopReranker:
    """Keeps the vector-search order. Useful as a baseline in benchmarks."""

    def rerank(self, query: str, hits: Sequence[Hit], top_k: int) -> list[RankedHit]:
        return [RankedHit(h, h.score) for h in hits[:top_k]]


class LexicalReranker:
    """Fraction of the query's words found in the passage. A dependency-free stand-in for tests."""

    _STOP = {"the", "a", "an", "of", "to", "in", "is", "are", "for", "what", "how", "many", "does", "do", "at"}

    def _tokens(self, text: str) -> set[str]:
        return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in self._STOP}

    def rerank(self, query: str, hits: Sequence[Hit], top_k: int) -> list[RankedHit]:
        q = self._tokens(query)
        scored = [RankedHit(h, len(q & self._tokens(h.text)) / max(1, len(q))) for h in hits]
        return sorted(scored, key=lambda r: r.score, reverse=True)[:top_k]
