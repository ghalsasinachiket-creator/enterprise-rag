"""Plain data containers shared across the ingestion pipeline."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A page-sized unit of source text (one PDF page, one markdown section, one block of CSV rows)."""
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A retrievable piece of text. `id` is deterministic, so re-ingesting the same file is idempotent."""
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
