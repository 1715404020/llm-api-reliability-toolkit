"""
Citation-preserving document ingestion for RAG / PDF-QA pipelines.

Deliverable template for Fiverr gigs:
  - "rag chatbot from your documents with accurate cited answers"
  - "pdf question answering assistant with citations and batch summaries"

Stdlib only for TXT/MD/HTML. PDF and DOCX use optional deps (pypdf / python-docx)
and degrade gracefully with a clear message if they are missing.

Why this file exists
--------------------
The #1 cause of "the chatbot makes things up" is that chunks lost their page
number during ingestion, so the model cannot cite anything and the app
hallucinates a plausible source. Every chunk here carries `source`, `page`
and `char_start/char_end`, and the citation string is generated from the
chunk, not from the model's memory.

Run:
    python rag_ingest.py --input docs/ --output chunks.jsonl --chunk-size 900
    python rag_ingest.py --input report.pdf --output chunks.jsonl --page-aware
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional

# Never crash on a Windows GBK console when a chunk contains CJK / emoji.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

SUPPORTED = {".txt", ".md", ".markdown", ".html", ".htm", ".json", ".pdf", ".docx"}
DEFAULT_EXCLUDES = [".*", "chunks.jsonl", "history.jsonl"]


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page: Optional[int]
    text: str
    char_start: int
    char_end: int
    token_estimate: int
    meta: Dict[str, Any] = field(default_factory=dict)

    def citation(self) -> str:
        """Human-readable citation string. Page 1 -> p.1."""
        base = os.path.basename(self.source)
        if self.page:
            return f"{base} p.{self.page}"
        return base


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------
def _strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = re.sub(r"&nbsp;?", " ", raw)
    raw = re.sub(r"&", "&", raw)
    raw = re.sub(r"<", "<", raw)
    raw = re.sub(r">", ">", raw)
    return re.sub(r"[ \t]+", " ", raw)


def load_pdf(path: str) -> List[tuple[Optional[int], str]]:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception:
        raise RuntimeError(
            "PDF support needs pypdf:  pip install pypdf\n"
            "If the PDF is a scan, OCR is required (ocrmypdf or pytesseract) - "
            "text extraction alone will return empty pages."
        )
    reader = PdfReader(path)
    out = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            out.append((i, page.extract_text() or ""))
        except Exception:
            out.append((i, ""))
    return out


def load_docx(path: str) -> List[tuple[Optional[int], str]]:
    try:
        import docx  # type: ignore
    except Exception:
        raise RuntimeError("DOCX support needs python-docx:  pip install python-docx")
    d = docx.Document(path)
    paras = [p.text for p in d.paragraphs]
    return [(None, "\n".join(paras))]


def load_plain(path: str) -> List[tuple[Optional[int], str]]:
    # utf-8-sig strips the BOM that Windows tools love to add - otherwise the
    # BOM leaks into the first chunk and shows up in every citation.
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        text = fh.read()
    if path.lower().endswith((".html", ".htm")):
        text = _strip_html(text)
    return [(None, text)]


def load_file(path: str) -> List[tuple[Optional[int], str]]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".docx":
        return load_docx(path)
    if ext == ".json":
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            data = [data]
        parts = []
        for i, item in enumerate(data):
            if isinstance(item, dict):
                title = item.get("title") or item.get("id") or f"item-{i}"
                body = item.get("text") or item.get("content") or json.dumps(item, ensure_ascii=False)
                parts.append(f"# {title}\n{body}")
            else:
                parts.append(str(item))
        return [(None, "\n\n".join(parts))]
    return load_plain(path)


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
def split_paragraphs(text: str) -> List[str]:
    text = re.sub(r"\r\n", "\n", text)
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    chunk_size: int = 900,
    overlap: int = 120,
    page: Optional[int] = None,
) -> List[tuple[str, int, int]]:
    """Overlap by characters, never split a paragraph unless it alone is too big."""
    if not text.strip():
        return []
    paras = split_paragraphs(text)
    chunks: List[tuple[str, int, int]] = []
    buf = ""
    start = 0
    cursor = 0
    for para in paras:
        if len(para) > chunk_size:
            if buf:
                chunks.append((buf, start, cursor))
                buf, start = "", cursor
            step = max(1, chunk_size - overlap)
            for i in range(0, len(para), step):
                piece = para[i:i + chunk_size]
                s = cursor + i
                chunks.append((piece, s, s + len(piece)))
            cursor += len(para) + 2
            continue
        candidate = (buf + "\n\n" + para) if buf else para
        if len(candidate) <= chunk_size:
            buf = candidate
            cursor += len(para) + 2
            continue
        chunks.append((buf, start, cursor))
        tail = buf[-overlap:] if overlap else ""
        start = max(0, cursor - len(tail))
        buf = (tail + "\n\n" + para) if tail else para
        cursor += len(para) + 2
    if buf.strip():
        chunks.append((buf, start, cursor))
    return [(c.strip(), s, s + len(c.strip())) for c, s, e in chunks if c.strip()]


def estimate_tokens(text: str) -> int:
    """Rough estimate: ~4 chars/token for English, ~1.6 chars/token for CJK."""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return int(cjk / 1.6 + other / 4) + 1


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def iter_files(input_path: str, excludes: Optional[List[str]] = None) -> Iterable[str]:
    excludes = excludes if excludes is not None else DEFAULT_EXCLUDES
    if os.path.isfile(input_path):
        yield input_path
        return
    for root, _dirs, files in os.walk(input_path):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() not in SUPPORTED:
                continue
            if any(fnmatch.fnmatch(f, pat) for pat in excludes):
                continue
            yield os.path.join(root, f)


def ingest(
    input_path: str,
    chunk_size: int = 900,
    overlap: int = 120,
    page_aware: bool = True,
    dedup: bool = True,
    excludes: Optional[List[str]] = None,
) -> List[Chunk]:
    chunks: List[Chunk] = []
    seen: set[str] = set()
    for path in iter_files(input_path, excludes):
        try:
            pages = load_file(path)
        except RuntimeError as exc:
            print(f"[skip] {path}: {exc}", flush=True)
            continue
        except Exception as exc:
            print(f"[skip] {path}: {type(exc).__name__}: {exc}", flush=True)
            continue

        if not page_aware:
            merged = "\n\n".join(t for _p, t in pages)
            pages = [(None, merged)]

        for page, text in pages:
            for piece, s, e in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
                h = hashlib.sha1(piece.encode("utf-8")).hexdigest()
                if dedup:
                    if h in seen:
                        continue
                    seen.add(h)
                cid = f"{os.path.basename(path)}:{page or 0}:{h[:8]}"
                chunks.append(Chunk(
                    chunk_id=cid,
                    source=path,
                    page=page,
                    text=piece,
                    char_start=s,
                    char_end=e,
                    token_estimate=estimate_tokens(piece),
                    meta={"sha1": h, "chars": len(piece)},
                ))
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="file or directory")
    ap.add_argument("--output", default="chunks.jsonl")
    ap.add_argument("--chunk-size", type=int, default=900)
    ap.add_argument("--overlap", type=int, default=120)
    ap.add_argument("--page-aware", action="store_true", default=True)
    ap.add_argument("--no-page-aware", dest="page_aware", action="store_false")
    ap.add_argument("--keep-duplicates", dest="dedup", action="store_false", default=True)
    ap.add_argument("--exclude", action="append", default=None,
                    help="glob pattern of filenames to skip (repeatable)")
    args = ap.parse_args()

    excludes = DEFAULT_EXCLUDES + (args.exclude or [])
    chunks = ingest(args.input, chunk_size=args.chunk_size, overlap=args.overlap,
                    page_aware=args.page_aware, dedup=args.dedup, excludes=excludes)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    pages = len({c.page for c in chunks if c.page})
    print(f"{len(chunks)} chunks -> {args.output}")
    print(f"sources: {len({c.source for c in chunks})}  pages covered: {pages}  "
          f"avg tokens: {sum(c.token_estimate for c in chunks) // max(1, len(chunks))}")
    print("\nsample citations:")
    for c in chunks[:5]:
        print("  -", c.citation(), "|", c.text[:60].replace("\n", " ") + "...")


if __name__ == "__main__":
    main()
