"""Embedders.

`SentenceTransformerEmbedder` is the real one (default: BAAI/bge-small-en-v1.5, 384 dims, CPU-friendly).
`HashEmbedder` is a tiny deterministic bag-of-words embedder with no downloads. It exists so tests and
benchmarks of the pipeline plumbing can run anywhere; it is lexical only, not semantic.

Both return L2-normalised float32 vectors, so cosine similarity equals the dot product.
"""
import hashlib
import re
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge models work best when *queries* (not documents) carry this prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # imported lazily: heavy, and not needed for tests

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self._query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)
        return vecs.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([self._query_prefix + text])[0]


class HashEmbedder:
    """Hashing-trick bag-of-words embedding. Deterministic across runs and machines (uses md5, not hash())."""

    _TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
    _STOP = {"the", "a", "an", "of", "to", "in", "on", "and", "is", "are", "for", "at", "by", "or", "what", "how"}

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in self._TOKEN.findall(text.lower()):
            if tok in self._STOP:
                continue
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._embed(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


def make_embedder(name: str = "bge") -> Embedder:
    """`bge` (default) -> real model; `hash` -> test embedder; anything else -> treated as a model name."""
    if name == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(DEFAULT_MODEL if name == "bge" else name)
