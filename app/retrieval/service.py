"""The retriever: access filter -> vector search -> access re-check -> cross-encoder re-rank."""
import logging
from dataclasses import dataclass

from app.auth import Principal
from app.config import Settings
from app.ingestion.embeddings import Embedder, make_embedder
from app.rbac import access_filter, combine_filters, is_allowed

from .reranker import CrossEncoderReranker, RankedHit, Reranker
from .vectorstore import QdrantStore, build_filter

log = logging.getLogger(__name__)


@dataclass
class Retriever:
    store: QdrantStore
    embedder: Embedder
    reranker: Reranker
    candidates: int = 25
    top_k: int = 5

    def retrieve(self, query: str, principal: Principal, *, departments: list[str] | None = None,
                 date_from: int | None = None, date_to: int | None = None,
                 top_k: int | None = None) -> list[RankedHit]:
        # The access filter always applies; whatever the caller asks for is ANDed on top, so it can only narrow.
        flt = combine_filters(access_filter(principal),
                              build_filter(departments=departments, date_from=date_from, date_to=date_to))
        hits = self.store.search(self.embedder.embed_query(query), limit=self.candidates, query_filter=flt)

        # Defence in depth: re-check every hit against the policy in plain code. This should never drop anything.
        allowed = [h for h in hits if is_allowed(principal, h.metadata["department"], h.metadata["tier_level"])]
        if len(allowed) != len(hits):
            log.error("ACCESS POLICY VIOLATION: %d hit(s) outside the policy for user %s were dropped",
                      len(hits) - len(allowed), principal.username)
        return self.reranker.rerank(query, allowed, top_k or self.top_k)


def build_retriever(settings: Settings) -> Retriever:
    embedder = make_embedder(settings.embedder)
    store = QdrantStore(settings.qdrant_collection, dim=embedder.dim,
                        url=settings.qdrant_url, path=settings.qdrant_path)
    return Retriever(store, embedder, CrossEncoderReranker(settings.reranker_model),
                     candidates=settings.candidates, top_k=settings.top_k)
