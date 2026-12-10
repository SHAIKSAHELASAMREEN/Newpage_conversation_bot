"""Domain objects + in-memory session store.

Sessions live in process memory with a TTL. That's a conscious simplification: the corpus per
user is ~10 short documents, so there is nothing worth persisting for an assessment build, and
it means uploaded resumes are never written to disk. The README covers what changes in prod.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from app.ingest.chunking import Chunk
from app.retrieval.bm25 import BM25


@dataclass
class Document:
    id: str
    kind: str                # "resume" | "job"
    label: str               # "Resume" | "Job #2: Senior Backend Engineer"
    filename: str
    n_words: int
    chunks: list[Chunk]
    job_number: int | None = None


@dataclass
class Turn:
    id: str
    question: str
    answer: str


@dataclass
class Session:
    id: str
    created: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    docs: list[Document] = field(default_factory=list)
    history: list[Turn] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)
    # derived index, rebuilt whenever docs change
    chunks: list[Chunk] = field(default_factory=list)
    matrix: np.ndarray | None = None
    bm25: BM25 | None = None

    @property
    def resume(self) -> Document | None:
        return next((d for d in self.docs if d.kind == "resume"), None)

    @property
    def jobs(self) -> list[Document]:
        return sorted((d for d in self.docs if d.kind == "job"), key=lambda d: d.job_number or 0)


class SessionStore:
    def __init__(self, ttl_seconds: int, max_sessions: int):
        self._ttl, self._max = ttl_seconds, max_sessions
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self) -> Session:
        with self._lock:
            self._evict()
            s = Session(id=uuid.uuid4().hex[:16])
            self._sessions[s.id] = s
            return s

    def get(self, sid: str) -> Session | None:
        with self._lock:
            self._evict()
            s = self._sessions.get(sid)
            if s:
                s.last_used = time.time()
            return s

    def _evict(self) -> None:
        now = time.time()
        for sid in [k for k, s in self._sessions.items() if now - s.last_used > self._ttl]:
            del self._sessions[sid]
        while len(self._sessions) >= self._max:  # oldest-first
            del self._sessions[min(self._sessions, key=lambda k: self._sessions[k].last_used)]

    def __len__(self) -> int:
        return len(self._sessions)
