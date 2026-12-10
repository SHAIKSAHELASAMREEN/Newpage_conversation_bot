"""Structure-aware chunking for resumes and job descriptions.

Why not fixed-size windows? Both document types are short and highly structured. A 500-token
window straddling "Requirements" and "Benefits" produces chunks that match everything and
mean nothing. So:

1. split into sections on headings (markdown, known resume/JD headings, ALL-CAPS lines);
2. inside a section, pack paragraphs/bullet-blocks up to `max_words` (≈ 220 tokens);
3. never cross a section boundary, and start a new chunk at a new "entry" (a non-bullet line
   such as a company/title header) once the current chunk is reasonably full, so one job
   history entry tends to stay in one chunk;
4. prefix every chunk's *embedding text* with "<doc label> / <section>" so a bullet like
   "Led migration to Kubernetes" still knows which document and section it came from.

No overlap: boundaries follow the document's own structure, so there is little to repair.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HEADINGS = re.compile(
    r"^(?:#{1,4}\s*)?(?:professional\s+|work\s+|relevant\s+)?"
    r"(summary|profile|objective|about(?:\s+(?:the\s+)?(?:role|us|company|team|you))?|experience|employment(?:\s+history)?|"
    r"education|skills|technical\s+skills|core\s+(?:skills|competencies)|projects|certifications?|awards|publications|"
    r"languages|interests|responsibilities|requirements|qualifications|(?:minimum|basic|preferred)\s+qualifications|"
    r"nice\s+to\s+have|preferred|bonus|what\s+you(?:'|’)ll\s+(?:do|need|bring)|who\s+you\s+are|"
    r"the\s+role|role\s+overview|benefits|perks|compensation|how\s+to\s+apply|tech\s+stack|our\s+stack)"
    r"\s*[:\-]?\s*$",
    re.I,
)
BULLET = re.compile(r"^\s*(?:[-*•▪◦·]|\d+[.)])\s+")


@dataclass
class Chunk:
    id: str            # stable citation id, e.g. "R-3" (resume) or "J2-5" (Job #2)
    doc_id: str
    doc_label: str
    section: str
    index: int         # position within the document
    text: str          # what the LLM and the user see
    embed_text: str    # what gets embedded / BM25-indexed (text + context header)

    @property
    def words(self) -> int:
        return len(self.text.split())


def _is_heading(line: str) -> str | None:
    s = line.strip()
    if not s or len(s.split()) > 6 or BULLET.match(s):
        return None
    if HEADINGS.match(s):
        return re.sub(r"^#+\s*", "", s).strip(" :-").title()
    letters = [c for c in s if c.isalpha()]
    if len(letters) >= 4 and all(c.isupper() for c in letters) and not s.endswith("."):
        return s.strip(" :-").title()
    return None


def split_sections(text: str) -> list[tuple[str, list[str]]]:
    """-> [(section_name, [paragraph, ...])]. Text before any heading is the 'Header' section."""
    sections: list[tuple[str, list[str]]] = []
    name, paras, buf = "Header", [], []

    def flush_para():
        if buf:
            paras.append("\n".join(buf).strip())
            buf.clear()

    for line in text.split("\n"):
        h = _is_heading(line)
        if h:
            flush_para()
            if paras:
                sections.append((name, paras[:]))
            name, paras = h, []
        elif not line.strip():
            flush_para()
        else:
            buf.append(line.rstrip())
    flush_para()
    if paras:
        sections.append((name, paras))
    return sections


def _split_long(para: str, max_words: int) -> list[str]:
    """Break an oversized paragraph on line boundaries, then sentences as a last resort."""
    units = para.split("\n")
    if len(units) == 1:
        units = re.split(r"(?<=[.!?])\s+", para)
    out, cur = [], []
    for u in units:
        if cur and sum(len(x.split()) for x in cur) + len(u.split()) > max_words:
            out.append("\n".join(cur))
            cur = []
        cur.append(u)
    if cur:
        out.append("\n".join(cur))
    return out


def chunk_document(text: str, doc_id: str, doc_label: str, prefix: str,
                   max_words: int = 170, soft_min_words: int = 70) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, paras in split_sections(text):
        units: list[str] = []
        for p in paras:
            units.extend(_split_long(p, max_words) if len(p.split()) > max_words else [p])
        cur: list[str] = []
        cur_words = 0

        def emit():
            nonlocal cur, cur_words
            if not cur:
                return
            body = "\n\n".join(cur).strip()
            i = len(chunks) + 1
            chunks.append(Chunk(
                id=f"{prefix}-{i}", doc_id=doc_id, doc_label=doc_label, section=section, index=i - 1,
                text=body, embed_text=f"{doc_label} / {section}\n{body}",
            ))
            cur, cur_words = [], 0

        for u in units:
            w = len(u.split())
            starts_entry = not BULLET.match(u)
            if cur and (cur_words + w > max_words or (cur_words >= soft_min_words and starts_entry)):
                emit()
            cur.append(u)
            cur_words += w
        emit()
    return chunks
