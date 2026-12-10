"""Retrieval-quality eval: does the chunk that *contains the answer* land in the top-k of its document?

Each case = (document, question, substring that must appear in a retrieved chunk). We compare
dense-only, BM25-only and the hybrid (RRF) retriever at a deliberately tight k (default 2 per
document) - at the production quota these sample docs are so small that nearly everything is
retrieved and the comparison would say nothing.

    python -m eval.retrieval_eval                 # uses EMBEDDINGS_PROVIDER (auto -> fastembed if available)
    EMBEDDINGS_PROVIDER=hashing python -m eval.retrieval_eval
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from app.config import Settings
from app.llm.mock_llm import MockLLM
from app.models import SessionStore
from app.retrieval.embeddings import build_embedder
from app.retrieval.retriever import RRF_K
from app.service import Engine

SAMPLES = Path(__file__).resolve().parent.parent / "app" / "samples"

# (doc: "resume" or job number, question, substring expected in a retrieved chunk)
CASES = [
    ("resume", "Did I reduce latency of a service?", "900 ms to 210 ms"),
    ("resume", "Have I led a cloud or infrastructure migration?", "EKS"),
    ("resume", "Do I have experience with vector search or embeddings?", "pgvector"),
    ("resume", "What certifications do I hold?", "Solutions Architect"),
    ("resume", "Have I mentored or managed people?", "Mentored"),
    ("resume", "Which cloud platforms have I not used in production?", "no production GCP"),
    ("resume", "How strong is my testing and CI background?", "31% to 78%"),
    ("resume", "Where did I study?", "Pune University"),
    (1, "Is Go required for this role?", "Experience with Go"),
    (1, "How many years of experience does it ask for?", "5+ years"),
    (1, "What does the team do about on-call and incidents?", "incident response"),
    (2, "Is GCP experience required?", "Vertex AI"),
    (2, "Do they want experience evaluating LLM answer quality?", "evaluation"),
    (2, "Is the role remote?", "Fully remote"),
    (2, "Do they want healthcare experience?", "HIPAA"),
    (3, "Does the job need TypeScript?", "React and TypeScript"),
    (3, "Is accessibility important?", "WCAG"),
    (3, "Where is the studio located?", "Bengaluru"),
]


def main(k: int = 2) -> int:
    s = Settings()
    emb = build_embedder(s.embeddings_provider, s.embeddings_model)
    eng = Engine(s, emb, MockLLM(), SessionStore(3600, 5))
    sess = eng.sessions.create()
    for kind, f in [("resume", "resume.txt"), ("job", "job1.txt"), ("job", "job2.txt"), ("job", "job3.txt")]:
        eng.add_document(sess, kind=kind, filename=f, data=(SAMPLES / f).read_bytes())
    docs = {"resume": sess.resume, **{j.job_number: j for j in sess.jobs}}
    pos = {c.id: i for i, c in enumerate(sess.chunks)}

    totals = {"dense": 0, "bm25": 0, "hybrid": 0}
    for key, q, needle in CASES:
        idx = [pos[c.id] for c in docs[key].chunks]
        dense = sess.matrix @ emb.embed_query(q)
        lex = sess.bm25.scores(q)
        r_d = {i: r for r, i in enumerate(sorted(idx, key=lambda i: -dense[i]))}
        r_l = {i: r for r, i in enumerate(sorted(idx, key=lambda i: -lex[i])) if lex[i] > 0}
        fused = {i: 1 / (RRF_K + r_d[i]) + (1 / (RRF_K + r_l[i]) if i in r_l else 0) for i in idx}
        picks = {
            "dense": sorted(idx, key=lambda i: -dense[i])[:k],
            "bm25": sorted((i for i in idx if lex[i] > 0), key=lambda i: -lex[i])[:k],
            "hybrid": sorted(idx, key=lambda i: -fused[i])[:k],
        }
        row = []
        for name, sel in picks.items():
            ok = any(needle.lower() in sess.chunks[i].text.lower() for i in sel)
            totals[name] += ok
            row.append("✓" if ok else "✗")
        print(f"{' '.join(row)}  [{key}] {q}")
    n = len(CASES)
    print(f"\nembedder={emb.name}  recall@{k} per document over {n} questions")
    for name, v in totals.items():
        print(f"  {name:7s} {v}/{n} = {v / n:.0%}")
    return totals["hybrid"]


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
