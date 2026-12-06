"""Chunking.

`recursive_chunk` is the baseline: split on the largest natural boundary that fits
(paragraph, line, sentence, clause, word), then pack pieces into chunks of up to
`size` characters with a small overlap. Sentences are only broken when a single
sentence is longer than `size`.

Every chunk keeps its parent's metadata (department, access_tier, page_number, ...) and
gets a deterministic ID, so re-ingesting a file overwrites its chunks instead of duplicating them.
"""
import uuid
from typing import Callable, Iterable

from .models import Chunk, Document

SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " "]
ID_NAMESPACE = uuid.UUID("6f1c2f0e-3b7a-4d51-9a4e-0c5d2b7f9a11")  # fixed: IDs stay stable across runs


def _atomize(text: str, size: int, seps: list[str]) -> list[str]:
    """Break text into pieces no longer than `size`, keeping separators attached so nothing is lost."""
    if len(text) <= size:
        return [text]
    if not seps:  # no separator left: hard split
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _atomize(text, size, rest)
    out: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        out.extend(_atomize(piece, size, rest) if len(piece) > size else [piece])
    return out


def recursive_chunk(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    """Split `text` into chunks of at most ~`size` characters, with ~`overlap` characters carried over."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    units = _atomize(text.strip(), size, SEPARATORS)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for unit in units:
        if cur and cur_len + len(unit) > size:
            chunks.append("".join(cur).strip())
            keep: list[str] = []  # carry the tail of the previous chunk forward as overlap
            kept = 0
            for prev in reversed(cur):
                if kept + len(prev) > overlap:
                    break
                keep.insert(0, prev)
                kept += len(prev)
            cur, cur_len = keep, kept
            while cur and cur_len + len(unit) > size:
                cur_len -= len(cur.pop(0))
        cur.append(unit)
        cur_len += len(unit)
    tail = "".join(cur).strip()
    if tail:
        chunks.append(tail)
    return [c for c in chunks if c]


def chunk_id(source: str, page: int | None, index: int, extra: str = "") -> str:
    """Deterministic UUID: same file + location + chunk position always gives the same ID."""
    key = f"{source}|{page if page is not None else ''}|{extra}|{index}"
    return str(uuid.uuid5(ID_NAMESPACE, key))


def chunk_documents(docs: Iterable[Document],
                    splitter: Callable[[str], list[str]] = recursive_chunk) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        m = doc.metadata
        # CSV blocks and markdown sections have no page number; use their position as part of the ID.
        extra = f"{m.get('row_start', '')}{m.get('section', '')}"
        for i, text in enumerate(splitter(doc.text)):
            chunks.append(Chunk(
                id=chunk_id(m["source"], m.get("page_number"), i, extra),
                text=text,
                metadata={**m, "chunk_index": i, "char_count": len(text)}))
    return chunks
