"""Hybrid, per-document-quota retrieval.

For each target document independently:
  dense cosine ranking  +  BM25 ranking  ->  Reciprocal Rank Fusion  ->  top-k_doc.

Why per-document quotas instead of one global top-k? In "compare my resume with these 4
jobs" a global top-k lets one verbose job description crowd the others (and the resume) out
of the context, and the model then confidently answers about only half the inputs. Quotas
make coverage a guarantee instead of a hope. Small documents (<= quota chunks) are included
whole - no point scoring five chunks to drop one.

Why hybrid? Dense embeddings blur exact tokens that matter in this domain (versions, tools,
"5+ years"); BM25 nails those but misses paraphrase ("led a team" vs "people management").
RRF needs no score calibration between the two, which matters because cosine and BM25
scales are incomparable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.ingest.chunking import Chunk
from app.models import Document, Session
from app.retrieval.embeddings import Embedder

RRF_K = 60


@dataclass
class Hit:
    chunk: Chunk
    dense: float
    bm25: float
    score: float


def per_doc_quota(n_docs: int, total_k: int, min_k: int, max_k: int) -> int:
    return max(min_k, min(max_k, total_k // max(n_docs, 1)))


def _ranks(scores: np.ndarray, idx: list[int], require_positive: bool) -> dict[int, int]:
    order = sorted(idx, key=lambda i: -scores[i])
    return {i: r for r, i in enumerate(order) if not require_positive or scores[i] > 0}


def retrieve(session: Session, query: str, docs: list[Document], embedder: Embedder,
             total_k: int, min_k: int, max_k: int) -> list[Hit]:
    if session.matrix is None or session.bm25 is None or not docs:
        return []
    qv = embedder.embed_query(query)
    dense = session.matrix @ qv
    lex = session.bm25.scores(query)
    pos = {c.id: i for i, c in enumerate(session.chunks)}
    k_doc = per_doc_quota(len(docs), total_k, min_k, max_k)

    hits: list[Hit] = []
    for doc in docs:
        idx = [pos[c.id] for c in doc.chunks]
        if len(idx) <= k_doc:
            chosen = {i: 0.0 for i in idx}
        else:
            r_dense = _ranks(dense, idx, False)
            r_lex = _ranks(lex, idx, True)
            fused = {i: 1 / (RRF_K + r_dense[i]) + (1 / (RRF_K + r_lex[i]) if i in r_lex else 0.0) for i in idx}
            chosen = dict(sorted(fused.items(), key=lambda kv: -kv[1])[:k_doc])
        for i, s in chosen.items():
            hits.append(Hit(session.chunks[i], float(dense[i]), float(lex[i]), s))
    # Present in reading order (doc order, then position) so the LLM sees coherent text.
    order = {d.id: n for n, d in enumerate(docs)}
    hits.sort(key=lambda h: (order[h.chunk.doc_id], h.chunk.index))
    return hits
