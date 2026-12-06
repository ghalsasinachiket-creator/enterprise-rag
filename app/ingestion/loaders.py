"""Loaders: turn PDFs, CSVs and markdown files into `Document` records with metadata.

Metadata convention (mirrors how client dumps usually arrive):
    <root>/<department>/<access_tier>/<YYYY-MM-DD>_<name>.<ext>

Every Document carries:
    source, department, access_tier, tier_level, date, date_int, format, page_number
`page_number` is a 1-based page for PDFs and None for CSV/markdown. It is what makes
page-level citations possible later.
"""
import logging
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Iterator

import pandas as pd
import pymupdf

from .models import Document

log = logging.getLogger(__name__)

TIER_LEVELS = {"public": 0, "internal": 1, "confidential": 2}
DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_")
CSV_ROWS_PER_DOC = 25


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def path_metadata(path: Path, root: Path) -> dict:
    """Derive department / access tier / date from the file's location and name."""
    rel = path.relative_to(root)
    parts = rel.parts
    if len(parts) < 3:
        raise ValueError(f"Expected <department>/<tier>/<file>, got {rel.as_posix()}")
    department, tier = parts[0], parts[1]
    if tier not in TIER_LEVELS:
        raise ValueError(f"Unknown access tier '{tier}' in {rel.as_posix()}")
    m = DATE_RE.match(path.name)
    if not m:
        raise ValueError(f"Filename must start with YYYY-MM-DD_: {path.name}")
    y, mo, d = (int(x) for x in m.groups())
    doc_date = date(y, mo, d)
    return {
        "source": rel.as_posix(),
        "department": department,
        "access_tier": tier,
        "tier_level": TIER_LEVELS[tier],
        "date": doc_date.isoformat(),
        "date_int": y * 10000 + mo * 100 + d,  # numeric, so vector DBs can range-filter on it
        "format": path.suffix.lstrip(".").lower(),
    }


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def _norm_line(text: str) -> str:
    """Normalise a block so 'Page 3' and 'Page 4' count as the same repeated footer."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text)).strip().lower()


def _page_blocks(page: "pymupdf.Page") -> list[str]:
    """Paragraph-level text blocks; wrapped lines inside a block are joined with spaces."""
    blocks = []
    for b in page.get_text("blocks", sort=True):
        if b[6] != 0:  # skip image blocks
            continue
        text = re.sub(r"\s*\n\s*", " ", b[4]).strip()
        if text:
            blocks.append(text)
    return blocks


def load_pdf(path: Path, base_meta: dict) -> list[Document]:
    with pymupdf.open(path) as pdf:
        pages = [_page_blocks(p) for p in pdf]

    # Drop headers/footers: blocks whose normalised text repeats on most pages.
    repeated: set[str] = set()
    if len(pages) >= 3:
        counts = Counter(n for blocks in pages for n in {_norm_line(b) for b in blocks})
        repeated = {n for n, c in counts.items() if c >= 0.6 * len(pages)}

    docs = []
    for page_no, blocks in enumerate(pages, start=1):
        kept = [b for b in blocks if _norm_line(b) not in repeated]
        text = "\n\n".join(kept).strip()
        if not text:
            log.warning("No text on %s page %d (scanned image? OCR not implemented)", path.name, page_no)
            continue
        docs.append(Document(text=text, metadata={**base_meta, "page_number": page_no}))
    return docs


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def load_csv(path: Path, base_meta: dict) -> list[Document]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    title = path.stem.split("_", 1)[-1].replace("_", " ")
    docs = []
    for start in range(0, len(df), CSV_ROWS_PER_DOC):
        part = df.iloc[start:start + CSV_ROWS_PER_DOC]
        # One line per row, "column=value" pairs, so every row is understandable on its own.
        lines = [" | ".join(f"{c}={v}" for c, v in row.items()) for _, row in part.iterrows()]
        text = f"Table: {title}\n" + "\n".join(lines)
        docs.append(Document(text=text, metadata={
            **base_meta, "page_number": None,
            "row_start": start + 1, "row_end": start + len(part)}))
    return docs


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
FRONT_MATTER_RE = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


def load_markdown(path: Path, base_meta: dict) -> list[Document]:
    raw = path.read_text(encoding="utf-8")
    raw = FRONT_MATTER_RE.sub("", raw, count=1)
    matches = list(HEADING_RE.finditer(raw))
    title = next((m.group(2).strip() for m in matches if len(m.group(1)) == 1), path.stem)

    docs = []
    boundaries = [m.start() for m in matches] + [len(raw)]
    if not matches:
        boundaries = [0, len(raw)]
    for i in range(len(boundaries) - 1):
        section = raw[boundaries[i]:boundaries[i + 1]].strip()
        heading_match = HEADING_RE.match(section)
        body = section[heading_match.end():].strip() if heading_match else section
        if not body:  # e.g. a lone H1 title line
            continue
        heading = heading_match.group(2).strip() if heading_match else title
        docs.append(Document(text=f"{heading}\n\n{body}", metadata={
            **base_meta, "page_number": None, "title": title, "section": heading}))
    return docs


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #
LOADERS = {".pdf": load_pdf, ".csv": load_csv, ".md": load_markdown}


def load_file(path: Path, root: Path) -> list[Document]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        log.info("Skipping unsupported file type: %s", path.name)
        return []
    return loader(path, path_metadata(path, root))


def iter_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in LOADERS)


def load_corpus(root: Path) -> Iterator[Document]:
    """Yield Documents for every supported file under root. Bad files are logged and skipped."""
    for path in iter_files(root):
        try:
            yield from load_file(path, root)
        except Exception:
            log.exception("Failed to load %s; skipping", path)
