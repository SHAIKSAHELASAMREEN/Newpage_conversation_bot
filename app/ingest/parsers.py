"""File -> clean text. Deliberately boring: PDF (pypdf), DOCX (python-docx), TXT/MD.

Known limits (documented in the README): no OCR for scanned PDFs, and multi-column PDF
layouts may interleave. We detect "no text extracted" and tell the user rather than
indexing an empty document.
"""
from __future__ import annotations

import io
import re
from pathlib import Path


class ParseError(ValueError):
    """User-fixable problem with an uploaded file."""


ALLOWED = {".pdf", ".docx", ".txt", ".md"}


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(filename: str, data: bytes, max_chars: int) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED:
        raise ParseError(f"Unsupported file type '{ext or filename}'. Use PDF, DOCX, TXT or MD.")
    try:
        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
        elif ext == ".docx":
            from docx import Document

            doc = Document(io.BytesIO(data))
            text = "\n".join(p.text for p in doc.paragraphs)
        else:
            text = data.decode("utf-8", errors="replace")
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(f"Could not read '{filename}': {type(exc).__name__}. Is the file corrupt or password-protected?") from exc

    text = _clean(text)
    if len(text) < 40:
        raise ParseError(f"No readable text found in '{filename}' (scanned PDF? OCR is not supported).")
    if len(text) > max_chars:
        raise ParseError(f"'{filename}' is too long ({len(text):,} chars; limit {max_chars:,}).")
    return text
