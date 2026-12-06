"""Semantic chunker.

Idea: embed every sentence, measure how different each sentence is from the next, and start a new chunk
where the difference is unusually large (the topic shifts). Chunks are also capped at `max_chars`, and a
chunk is not closed before it reaches `min_chars`, so you do not get a pile of tiny fragments.

`SemanticChunker(embedder).split` has the same signature as `recursive_chunk(text) -> list[str]`, so it
plugs straight into `chunk_documents(...)` and the ingestion pipeline.

Cost: every sentence is embedded once for chunking, and again as part of its chunk when the chunks are
ingested. The benchmark in benchmarks/chunker_comparison.py measures that overhead.
"""
import re

import numpy as np

from .chunking import recursive_chunk
from .embeddings import Embedder

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends and line breaks (CSV rows and list items each become one unit)."""
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


class SemanticChunker:
    def __init__(self, embedder: Embedder, max_chars: int = 800, min_chars: int = 250,
                 percentile: float = 80.0):
        if min_chars >= max_chars:
            raise ValueError("min_chars must be smaller than max_chars")
        self.embedder = embedder
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.percentile = percentile

    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text)
        if not sentences:
            return []
        if len(" ".join(sentences)) <= self.min_chars:
            return [" ".join(sentences)]

        vectors = self.embedder.embed_documents(sentences)  # unit length, so dot product == cosine similarity
        distances = 1.0 - np.sum(vectors[:-1] * vectors[1:], axis=1)  # distances[i]: sentence i -> i+1
        # With very few sentences a percentile is meaningless, so only the size cap applies.
        threshold = float(np.percentile(distances, self.percentile)) if len(distances) >= 3 else np.inf

        chunks: list[str] = []
        current: list[str] = []
        length = 0

        def flush() -> None:
            nonlocal current, length
            if current:
                chunks.append(" ".join(current))
            current, length = [], 0

        for i, sentence in enumerate(sentences):
            if len(sentence) > self.max_chars:  # one enormous "sentence": fall back to the recursive splitter
                flush()
                chunks.extend(recursive_chunk(sentence, self.max_chars, 0))
                continue
            if current and length + 1 + len(sentence) > self.max_chars:
                flush()
            current.append(sentence)
            length += len(sentence) + (1 if len(current) > 1 else 0)
            topic_shift = i < len(distances) and distances[i] > threshold
            if topic_shift and length >= self.min_chars:
                flush()
        flush()
        return chunks
