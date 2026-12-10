"""Application service: document ingestion + index maintenance. HTTP-agnostic so it is unit-testable."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

import numpy as np

from app.config import Settings
from app.ingest.chunking import chunk_document
from app.ingest.parsers import ParseError, extract_text
from app.llm.base import LLM
from app.models import Document, Session, SessionStore
from app.observability import DOCS_INGESTED, GUARDRAIL_HITS
from app.rag.guardrails import looks_like_injection
from app.retrieval.bm25 import BM25
from app.retrieval.embeddings import Embedder


@dataclass
class Engine:
    settings: Settings
    embedder: Embedder
    llm: LLM
    sessions: SessionStore

    # -- ingestion -------------------------------------------------------------
    def add_document(self, session: Session, *, kind: str, filename: str, data: bytes | None = None,
                     text: str | None = None, label: str | None = None) -> tuple[Document, list[str]]:
        if kind not in ("resume", "job"):
            raise ParseError("kind must be 'resume' or 'job'.")
        if text is None:
            if len(data or b"") > self.settings.max_upload_bytes:
                raise ParseError(f"File too large (limit {self.settings.max_upload_bytes // 1024 // 1024} MB).")
            text = extract_text(filename, data or b"", self.settings.max_doc_chars)
        else:
            text = text.strip()
            if len(text) < 40:
                raise ParseError("Pasted text is too short to be a resume or job posting.")
            if len(text) > self.settings.max_doc_chars:
                raise ParseError(f"Text too long (limit {self.settings.max_doc_chars:,} characters).")

        warnings: list[str] = []
        if looks_like_injection(text):
            GUARDRAIL_HITS.labels("document_injection_phrase").inc()
            warnings.append("This document contains text that looks like instructions to an AI "
                            "(e.g. 'ignore previous instructions'). It will be treated as plain content, never obeyed.")

        with session.lock:
            if kind == "job":
                if len(session.jobs) >= self.settings.max_jobs_per_session:
                    raise ParseError(f"At most {self.settings.max_jobs_per_session} job postings per session.")
                number = max((j.job_number or 0 for j in session.jobs), default=0) + 1
                title = (label or _guess_title(text, filename)).strip()[:70]
                doc_label, prefix = f"Job #{number}: {title}", f"J{number}"
            else:
                number, doc_label, prefix = None, "Resume", "R"
                session.docs = [d for d in session.docs if d.kind != "resume"]  # one resume per session
            doc_id = uuid.uuid4().hex[:10]
            chunks = chunk_document(text, doc_id, doc_label, prefix,
                                    self.settings.chunk_max_words, self.settings.chunk_soft_min_words)
            doc = Document(doc_id, kind, doc_label, filename, len(text.split()), chunks, number)
            session.docs.append(doc)
            self._rebuild_index(session)
        DOCS_INGESTED.labels(kind).inc()
        return doc, warnings

    def remove_document(self, session: Session, doc_id: str) -> bool:
        with session.lock:
            before = len(session.docs)
            session.docs = [d for d in session.docs if d.id != doc_id]
            self._rebuild_index(session)
            return len(session.docs) < before

    def _rebuild_index(self, session: Session) -> None:
        """Re-embed everything. At this scale (tens of chunks) it's milliseconds and avoids
        incremental-index bookkeeping bugs."""
        session.docs.sort(key=lambda d: (d.kind != "resume", d.job_number or 0))
        session.chunks = [c for d in session.docs for c in d.chunks]
        if session.chunks:
            session.matrix = self.embedder.embed_passages([c.embed_text for c in session.chunks])
            session.bm25 = BM25([c.embed_text for c in session.chunks])
        else:
            session.matrix, session.bm25 = np.zeros((0, 1), np.float32), None


def _guess_title(text: str, filename: str) -> str:
    for line in text.split("\n"):
        line = re.sub(r"^(job\s*title|position|role)\s*[:\-]\s*", "", line.strip(), flags=re.I).strip("# *")
        if line:
            return line
    return filename.rsplit(".", 1)[0]
